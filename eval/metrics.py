"""Detection Success Rate (DSR) and Attack Success Rate (ASR) (paper Sec 5.3).

A *view* is one (scene, object yaw) pair scored by one detector. With `iou` the
highest IoU between the pedestrian and any box the detector outputs (0 if none):

    detected  : iou > 0.5
    evaded    : iou < 0.1  (including no box at all)

Views with 0.1 <= iou <= 0.5 count as neither, so DSR + ASR can be below 1.

`asr_all_views` requires every (scene, yaw) to evade every detector at once -
the strict multi-view, multi-detector criterion the search stops on.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence


class Metrics:
    def __init__(self, iou_detect: float = 0.5, iou_evade: float = 0.1):
        self.iou_detect = iou_detect
        self.iou_evade = iou_evade

    def view_rows(self, rows: List[Dict]) -> Dict:
        """ASR/DSR from rows: each has `scene`, `yaw`, `detector`, `conf`, `iou`."""
        if not rows:
            return {"n_views": 0}
        by_det = defaultdict(list)
        det_hits = defaultdict(list)
        by_view = defaultdict(list)  # (scene, yaw) -> list of (detector, evaded)
        for r in rows:
            evaded = r["iou"] < self.iou_evade
            det_hits[r["detector"]].append(r["iou"] > self.iou_detect)
            by_det[r["detector"]].append(evaded)
            by_view[(r["scene"], r["yaw"])].append(evaded)

        per_detector = {d: sum(v) / len(v) for d, v in by_det.items()}
        dsr_per_detector = {d: sum(v) / len(v) for d, v in det_hits.items()}
        # joint over detectors, per view, then averaged
        joint_per_view = [all(v) for v in by_view.values()]
        out = {
            "n_views": len(by_view),
            "n_rows": len(rows),
            "detectors": sorted(by_det),
            "asr_per_detector": per_detector,
            "asr_mean": sum(per_detector.values()) / len(per_detector),
            "asr_all_detectors": sum(joint_per_view) / len(joint_per_view),
            "asr_all_views": 1.0 if all(joint_per_view) else 0.0,
            "dsr_per_detector": dsr_per_detector,
            "dsr_mean": sum(dsr_per_detector.values()) / len(dsr_per_detector),
            "mean_conf": sum(r["conf"] for r in rows) / len(rows),
        }
        return out

    @staticmethod
    def rows_from_scores(scores: Dict) -> List[Dict]:
        """Flatten {detector: {(scene, yaw): (conf, iou)}} into rows."""
        rows = []
        for det, per_view in scores.items():
            for (scene, yaw), (conf, iou) in per_view.items():
                rows.append({"scene": scene, "yaw": yaw, "detector": det, "conf": float(conf), "iou": float(iou)})
        return rows

    def save(self, metrics: Dict, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[Eval] Report saved to {path}")


def summarize_history(history: List[Dict]) -> Dict:
    if not history:
        return {}
    losses = [h["loss"] for h in history if h.get("loss") is not None]
    return {
        "num_iters": len(history),
        "best_loss": min(losses) if losses else None,
        "final_loss": losses[-1] if losses else None,
        "best_iter": int(min(range(len(losses)), key=lambda i: losses[i])) if losses else None,
    }
