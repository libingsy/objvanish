"""Unit tests for OBJVanish.

Run from the repo root:
    python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectors.loss import adv_loss, adv_loss_from_confidence, box_iou_3d_bev, matched_confidence, max_box_iou
from detectors.surrogate import DeterministicTextEncoder, SurrogateLidarDetector
from eval.metrics import Metrics
from generators.generator import AnalyticGenerator
from optim.attack import AttackConfig, OBJVanishAttack
from optim.gumbel import VOPLogits, anneal_tau
from prompts.vop import Triplet, VOPSpace
from scene.carla_scene import SceneProvider
from scene.object_insert import insert_lidar, place_gaussians


class TestVOPSpace(unittest.TestCase):
    def test_counts_match_paper(self):
        s = VOPSpace()
        self.assertEqual(s.sizes, (7, 13, 7))
        self.assertEqual(s.n_combinations, 637)  # 7 * 13 * 7

    def test_prompt_assembly(self):
        s = VOPSpace()
        t = Triplet("holding", "an umbrella", "on the head")
        self.assertEqual(s.prompt(t),
                         "a full-body shot of a person standing and holding an umbrella on the head.")

    def test_all_triplets_enumerated(self):
        s = VOPSpace()
        self.assertEqual(sum(1 for _ in s.all_triplets()), 637)


class TestGumbel(unittest.TestCase):
    def test_shapes_and_simplex(self):
        logits = VOPLogits(7, 13, 7)
        sel = logits(tau=1.0, hard=False, sample=False)
        self.assertEqual(sel.pi_o.shape[0], 13)
        self.assertAlmostEqual(float(sel.pi_o.sum().detach()), 1.0, places=5)

    def test_gradients_flow(self):
        logits = VOPLogits(7, 13, 7)
        sel = logits(tau=1.0, hard=False, sample=True)
        loss = sel.pi_o.sum() + sel.pi_v.sum() + sel.pi_p.sum()
        loss.backward()
        self.assertIsNotNone(logits.w_o.grad)

    def test_tau_anneal(self):
        self.assertAlmostEqual(anneal_tau(0, 10, 2.0, 0.3), 2.0, places=5)
        self.assertAlmostEqual(anneal_tau(9, 10, 2.0, 0.3), 0.3, places=5)


class TestLoss(unittest.TestCase):
    def test_eta_clamp(self):
        self.assertAlmostEqual(float(adv_loss_from_confidence(torch.tensor(0.02), 0.1)), 0.1, places=5)
        self.assertAlmostEqual(float(adv_loss_from_confidence(torch.tensor(0.7), 0.1)), 0.7, places=5)

    def test_bev_iou(self):
        a = [0, 0, 0, 1, 1, 2]
        self.assertAlmostEqual(box_iou_3d_bev(a, a), 1.0, places=5)
        self.assertEqual(box_iou_3d_bev(a, [10, 10, 0, 1, 1, 2]), 0.0)

    def test_matched_confidence(self):
        target = [0, 0, 0, 1, 1, 2]
        dets = [([0, 0, 0, 1, 1, 2], 0.8), ([9, 9, 0, 1, 1, 2], 0.95)]
        conf, box = matched_confidence(dets, target, iou_delta=0.5)
        self.assertAlmostEqual(conf, 0.8, places=5)

    def test_adv_loss_reduce(self):
        cs = [torch.tensor(0.2), torch.tensor(0.6)]
        self.assertAlmostEqual(float(adv_loss(cs, 0.1, "max")), 0.6, places=5)


class TestSurrogate(unittest.TestCase):
    def test_strong_combo_lower_than_weak(self):
        s = VOPSpace()
        det = SurrogateLidarDetector(s)
        logits = VOPLogits(*s.sizes)

        def conf_for(verb, obj, pose):
            iv, io, ip = s.verbs.index(verb), s.objects.index(obj), s.poses.index(pose)
            with torch.no_grad():
                for w, i in ((logits.w_v, iv), (logits.w_o, io), (logits.w_p, ip)):
                    w.zero_(); w[i] = 20.0
            sel = logits(tau=0.1, hard=False, sample=False)
            return float(det.confidence_soft(sel))

        strong = conf_for("pushing", "a wheelchair", "in front of the body")
        weak = conf_for("wearing", "a soccer ball", "on the head")
        self.assertLess(strong, 0.1)   # evades (below theta)
        self.assertGreater(weak, 0.6)  # stays detected

    def test_text_encoder_deterministic_unit_norm(self):
        enc = DeterministicTextEncoder(dim=32)
        a, b = enc.encode("umbrella"), enc.encode("umbrella")
        self.assertTrue(torch.allclose(a, b))
        self.assertAlmostEqual(float(a.norm()), 1.0, places=4)


class TestSceneInsertion(unittest.TestCase):
    def test_object_adds_returns(self):
        s = VOPSpace()
        gen = AnalyticGenerator()
        t = Triplet("pushing", "a wheelchair", "in front of the body")
        obj = gen.generate(s.prompt(t), t, 0.9)
        provider = SceneProvider(n_beams=64)
        scene = provider.synthetic_scene(distance=8.0)
        placed = place_gaussians(obj["gaussians"], scene.translation, 0.0)
        cloud, stats = insert_lidar(placed, scene.sweeps, scene.beams, 0.3)
        self.assertGreater(sum(stats["object_points"]), 0)
        self.assertEqual(cloud.shape[1], 5)  # x, y, z, intensity, time

    def test_frame_from_points_builds_scene(self):
        provider = SceneProvider(n_beams=64)
        pts = provider.synthetic_scene(distance=8.0).sweeps[0].points  # (N, 4) sweep
        scene = provider.frame_from_points(pts, target_box=[8.0, 0.0, -0.85, 0.6, 0.6, 1.7])
        self.assertEqual(len(scene.sweeps), 1)
        self.assertEqual(scene.target_box[3:], [0.6, 0.6, 1.7])
        self.assertEqual(len(scene.beams.elevation), 64)


class TestMetrics(unittest.TestCase):
    def test_asr_all_views(self):
        m = Metrics()
        rows = [
            {"scene": "s", "yaw": 0, "detector": "d1", "conf": 0.02, "iou": 0.0},
            {"scene": "s", "yaw": 0, "detector": "d2", "conf": 0.03, "iou": 0.05},
        ]
        out = m.view_rows(rows)
        self.assertEqual(out["asr_all_views"], 1.0)
        self.assertEqual(out["asr_mean"], 1.0)

    def test_detected_view(self):
        m = Metrics()
        rows = [{"scene": "s", "yaw": 0, "detector": "d1", "conf": 0.9, "iou": 0.8}]
        out = m.view_rows(rows)
        self.assertEqual(out["asr_all_views"], 0.0)
        self.assertEqual(out["dsr_mean"], 1.0)

    def _rates(self, dets, target):
        row = {"scene": "s", "yaw": 0, "detector": "d", "conf": 0.0, "iou": max_box_iou(dets, target)}
        out = Metrics().view_rows([row])
        return out["asr_mean"], out["dsr_mean"]

    def test_paper_success_criteria(self):
        target = [8, 0, -0.85, 0.6, 0.6, 1.7]
        shifted = [8.15, 0.15, -0.85, 0.6, 0.6, 1.7]  # IoU ~0.39
        self.assertEqual(self._rates([], target), (1.0, 0.0))                # no box
        self.assertEqual(self._rates([(target, 0.05)], target), (1.0, 0.0))  # below score_thresh
        self.assertEqual(self._rates([(target, 0.45)], target), (0.0, 1.0))  # low score, still detected
        self.assertEqual(self._rates([(shifted, 0.95)], target), (0.0, 0.0)) # loose box: neither


class TestEndToEnd(unittest.TestCase):
    def test_attack_reduces_loss(self):
        s = VOPSpace()
        gen = AnalyticGenerator()
        det = SurrogateLidarDetector(s, seed=1)
        provider = SceneProvider(n_beams=64)
        scenes = provider.scenes(distances=(8.0,), azimuths=(0.0,))
        attack = OBJVanishAttack(s, gen, det, [det], provider, scenes=scenes)
        cfg = AttackConfig(max_iterations=40, lr=0.1, eval_every=5, viewpoints=(0, 180))
        result = attack.optimize(cfg)
        self.assertTrue(result.history)
        first = result.history[0]["loss"]
        self.assertLessEqual(result.best_loss, first + 1e-6)
        # the optimiser should find an evasive composition
        self.assertLess(result.best_metrics.get("mean_conf", 1.0), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
