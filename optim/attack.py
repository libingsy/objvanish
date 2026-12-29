"""OBJVanish prompt-driven adversarial optimisation (paper Sec 4.1).

The attack learns the VOP logits (w_v, w_o, w_p) that drive the generator G to a
human-object composition evading the LiDAR detector(s). Each step:

  1. anneal the Gumbel-Softmax temperature tau;
  2. draw a soft VOP selection pi = Gumbel-Softmax(w; tau);
  3. read the differentiable surrogate detector's confidence on that selection;
  4. L_adv = max(confidence, eta)  (Eq. 4);  back-propagate; Adam step (lr 1e-4).

The surrogate replaces the (non-differentiable) victim detector during
optimisation - the paper's white-box surrogate. Periodically the current hard
arg-max triplet (Eq. 7) is realised: G generates the object, it is inserted into
each scene at each yaw, and every evaluation detector scores it (DSR/ASR). The
search stops when every view evades every detector (`asr_all_views == 1`).
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from detectors.loss import adv_loss_from_confidence, max_box_iou
from eval.metrics import Metrics, summarize_history
from optim.gumbel import VOPLogits, anneal_tau
from prompts.vop import Triplet, VOPSpace
from scene.object_insert import insert_lidar, place_gaussians


@dataclass
class AttackConfig:
    max_iterations: int = 300
    lr: float = 1e-4
    eta: float = 0.1
    score_thresh: float = 0.1  # boxes scoring below this are not output
    tau_start: float = 2.0
    tau_end: float = 0.3
    eval_every: int = 10
    viewpoints: Sequence[int] = (0, 90, 180, 270)
    intensity: float = 0.3
    sample_gumbel: bool = True
    seed: int = 42
    loss_reduce: str = "mean"


@dataclass
class AttackResult:
    best_triplet: Optional[Triplet]
    best_prompt: str
    best_loss: float
    best_metrics: Dict
    history: List[Dict] = field(default_factory=list)
    distributions: Dict = field(default_factory=dict)
    stopped_early: bool = False
    benign_metrics: Dict = field(default_factory=dict)


class OBJVanishAttack:
    def __init__(self, space: VOPSpace, generator, surrogate, detectors, scene_provider,
                 scenes=None, device: str = "cpu"):
        self.space = space
        self.generator = generator
        self.surrogate = surrogate          # differentiable, for the optimisation gradient
        self.detectors = detectors          # evaluation ensemble (surrogate or OpenPCDet)
        self.scene_provider = scene_provider
        self.scenes = scenes if scenes is not None else scene_provider.scenes()
        self.device = device

    # -- benign baseline: a plain standing pedestrian, no auxiliary object ---
    def evaluate_benign(self, viewpoints: Sequence[int], intensity: float, score_thresh: float) -> Dict:
        prompt = self.space.base + " ."
        obj = self.generator.generate(prompt, triplet=None, occlusion=0.0)
        return self._score_object(obj["gaussians"], None, prompt, viewpoints, intensity, score_thresh)

    # -- realise + score the current hard selection -------------------------
    def evaluate_triplet(self, triplet: Triplet, viewpoints: Sequence[int], intensity: float,
                         score_thresh: float) -> Dict:
        io = self.space.objects.index(triplet.obj)
        occlusion = self.space.object_weights()[io]
        prompt = self.space.prompt(triplet)
        obj = self.generator.generate(prompt, triplet, occlusion)
        return self._score_object(obj["gaussians"], triplet, prompt, viewpoints, intensity,
                                  score_thresh, backend=obj.get("backend"))

    def _score_object(self, gaussians, triplet, prompt, viewpoints, intensity, score_thresh,
                      backend=None) -> Dict:
        scores = {det.name: {} for det in self.detectors}
        for scene in self.scenes:
            for yaw in viewpoints:
                placed = place_gaussians(gaussians, scene.translation, float(yaw), device=self.device)
                cloud, stats = insert_lidar(placed, scene.sweeps, scene.beams, intensity)
                n_obj = int(sum(stats.get("object_points", []) or [0]))
                points = np.asarray(cloud, dtype=np.float32)[:, :4]
                for det in self.detectors:
                    key = f"{scene.name}|{yaw}|{det.name}"
                    conf, dets = det.score_cloud(points, scene.target_box, triplet=triplet,
                                              view_key=key, n_object=n_obj)
                    scores[det.name][(scene.name, yaw)] = (
                        conf, max_box_iou(dets, scene.target_box, score_thresh))
        rows = Metrics.rows_from_scores(scores)
        metrics = Metrics().view_rows(rows)
        return {"prompt": prompt, "triplet": triplet, "metrics": metrics, "backend": backend}

    # -- main loop ----------------------------------------------------------
    def optimize(self, cfg: AttackConfig) -> AttackResult:
        torch.manual_seed(cfg.seed)
        logits = VOPLogits(*self.space.sizes).to(self.device)
        opt = torch.optim.Adam(logits.parameters(), lr=cfg.lr)

        history: List[Dict] = []
        best = {"loss": float("inf"), "triplet": None, "prompt": "", "metrics": {}}
        stopped_early = False
        t0 = time.time()

        benign = self.evaluate_benign(cfg.viewpoints, cfg.intensity, cfg.score_thresh)
        bm0 = benign["metrics"]
        print(f"[benign] a plain standing pedestrian: DSR(mean)={bm0.get('dsr_mean', 0):.2f} "
              f"mean_conf={bm0.get('mean_conf', 0):.2f}  (should be detected)", flush=True)

        min_step_to_stop = 2 * cfg.eval_every
        for step in range(cfg.max_iterations):
            tau = anneal_tau(step, cfg.max_iterations, cfg.tau_start, cfg.tau_end)
            sel = logits(tau=tau, hard=False, sample=cfg.sample_gumbel)
            conf = self.surrogate.confidence_soft(sel)
            loss = adv_loss_from_confidence(conf, cfg.eta)
            opt.zero_grad()
            loss.backward()
            opt.step()

            do_eval = (step % cfg.eval_every == 0) or (step == cfg.max_iterations - 1)
            if not do_eval:
                continue

            iv, io, ip = logits.hard_indices()
            triplet = self.space.triplet(iv, io, ip)
            rec = self.evaluate_triplet(triplet, cfg.viewpoints, cfg.intensity, cfg.score_thresh)
            m = rec["metrics"]
            entry = {
                "iter": step,
                "tau": round(tau, 4),
                "loss": float(loss.detach()),
                "surrogate_conf": float(conf.detach()),
                "triplet": triplet.phrase(),
                "prompt": rec["prompt"],
                "asr_mean": m.get("asr_mean"),
                "asr_all_detectors": m.get("asr_all_detectors"),
                "asr_all_views": m.get("asr_all_views"),
                "mean_conf": m.get("mean_conf"),
            }
            history.append(entry)
            print(f"[step {step:3d}] tau={tau:.2f} loss={entry['loss']:.3f} "
                  f"surr={entry['surrogate_conf']:.3f} asr_mean={m.get('asr_mean', 0):.2f} "
                  f"asr_all_views={m.get('asr_all_views', 0):.0f}  '{triplet.phrase()}'", flush=True)

            if entry["loss"] < best["loss"]:
                best = {"loss": entry["loss"], "triplet": triplet, "prompt": rec["prompt"], "metrics": m}

            if m.get("asr_all_views", 0.0) >= 1.0 and step >= min_step_to_stop:
                print(f"[stop] every view evades every detector at step {step}", flush=True)
                stopped_early = True
                break

        print(f"[done] {len(history)} evals in {time.time() - t0:.1f}s", flush=True)
        return AttackResult(
            best_triplet=best["triplet"],
            best_prompt=best["prompt"],
            best_loss=best["loss"],
            best_metrics=best["metrics"],
            history=history,
            distributions=logits.distributions(),
            stopped_early=stopped_early,
            benign_metrics=bm0,
        )
