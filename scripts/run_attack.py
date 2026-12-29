#!/usr/bin/env python
"""OBJVanish main entry: optimise a VOP prompt that evades LiDAR 3D detection.

CPU demo (no weights, seconds):
    python scripts/run_attack.py --config configs/default.yaml

Full pipeline (MV-Adapter + LGM, six OpenPCDet detectors):
    conda activate lgm
    python scripts/run_attack.py --config configs/full.yaml --use_real_models
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from detectors import SurrogateLidarDetector, build_detectors  # noqa: E402
from eval.metrics import summarize_history  # noqa: E402
from generators.generator import build_generator  # noqa: E402
from optim.attack import AttackConfig, OBJVanishAttack  # noqa: E402
from prompts.vop import VOPSpace  # noqa: E402
from scene.carla_scene import SceneProvider  # noqa: E402
from utils.device import resolve_device  # noqa: E402
from utils.seed import seed_everything  # noqa: E402


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_space(cfg: dict) -> VOPSpace:
    vop = cfg.get("vop", {})
    return VOPSpace(base=vop.get("base", "a full-body shot of a person standing"))


def main():
    ap = argparse.ArgumentParser(description="OBJVanish prompt-driven LiDAR evasion attack")
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--use_real_models", action="store_true", help="MV-Adapter+LGM generator and OpenPCDet detectors")
    ap.add_argument("--max_iters", type=int, default=None, help="override optimization.max_iterations")
    ap.add_argument("--output", default=None, help="override output directory")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp = cfg.get("experiment", {})
    opt = cfg.get("optimization", {})
    sc = cfg.get("scene", {})
    seed_everything(int(exp.get("seed", 42)))
    device = resolve_device(exp.get("device", "auto"))

    space = build_space(cfg)
    print(f"[VOP] {space.describe()}")

    generator = build_generator(cfg, args.use_real_models)
    detectors = build_detectors(cfg, space, args.use_real_models, device=device)
    # Optimisation always uses the differentiable surrogate (the paper's white-box
    # surrogate); with real detectors this is the white-box -> black-box transfer.
    surrogate = SurrogateLidarDetector(space, device=device, seed=int(exp.get("seed", 42)))

    provider = SceneProvider(n_beams=int(sc.get("n_beams", 64)),
                             sensor_height=float(sc.get("sensor_height", 1.73)))
    scenes = provider.scenes(distances=tuple(sc.get("distances", (8.0,))),
                             azimuths=tuple(sc.get("azimuths", (0.0,))),
                             seed=int(exp.get("seed", 42)))
    print(f"[Scene] {len(scenes)} scene(s): {[s.name for s in scenes]}")

    attack = OBJVanishAttack(space, generator, surrogate, detectors, provider, scenes=scenes, device=device)
    acfg = AttackConfig(
        max_iterations=int(args.max_iters or opt.get("max_iterations", 300)),
        lr=float(opt.get("lr", 1e-4)),
        eta=float(opt.get("eta", 0.1)),
        score_thresh=float(cfg.get("detectors", {}).get("score_thresh", 0.1)),
        tau_start=float(opt.get("tau_start", 2.0)),
        tau_end=float(opt.get("tau_end", 0.3)),
        eval_every=int(opt.get("eval_every", 10)),
        viewpoints=tuple(opt.get("viewpoints", (0, 90, 180, 270))),
        intensity=float(opt.get("intensity", 0.3)),
        sample_gumbel=bool(opt.get("sample_gumbel", True)),
        seed=int(exp.get("seed", 42)),
        loss_reduce=str(opt.get("loss_reduce", "mean")),
    )
    result = attack.optimize(acfg)

    out_dir = Path(args.output or os.path.join(exp.get("output_dir", "./outputs"), exp.get("name", "objvanish")))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "history.json", "w") as f:
        json.dump(result.history, f, indent=2)
    summary = {
        "config": args.config,
        "use_real_models": args.use_real_models,
        "vop": space.describe(),
        "best_prompt": result.best_prompt,
        "best_triplet": result.best_triplet.phrase() if result.best_triplet else None,
        "best_loss": result.best_loss,
        "best_metrics": result.best_metrics,
        "benign_metrics": result.benign_metrics,
        "stopped_early": result.stopped_early,
        "history_summary": summarize_history(result.history),
        "final_distributions": result.distributions,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== OBJVanish summary ===")
    if result.benign_metrics:
        print(f"benign DSR  : {result.benign_metrics.get('dsr_mean', 0):.3f}  (plain pedestrian, should be ~detected)")
    print(f"best prompt : {result.best_prompt}")
    print(f"best loss   : {result.best_loss:.4f}")
    bm = result.best_metrics
    if bm:
        print(f"ASR (mean)  : {bm.get('asr_mean', 0):.3f}   ASR(all detectors/view): {bm.get('asr_all_detectors', 0):.3f}")
        print(f"ASR per det : {json.dumps({k: round(v, 3) for k, v in bm.get('asr_per_detector', {}).items()})}")
    print(f"outputs     : {out_dir}")

    for det in detectors:
        if hasattr(det, "close"):
            det.close()


if __name__ == "__main__":
    main()
