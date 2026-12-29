#!/usr/bin/env python
"""Generate one 3D human-object composition from a VOP triplet and save it.

CPU demo:
    python scripts/generate_object.py --verb holding --object "an umbrella" --pose "on the head"

Full pipeline (MV-Adapter + LGM):
    conda activate lgm
    python scripts/generate_object.py --config configs/full.yaml --use_real_models \
        --verb pushing --object "a wheelchair" --pose "in front of the body"
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from generators.generator import build_generator  # noqa: E402
from prompts.vop import Triplet, VOPSpace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--use_real_models", action="store_true")
    ap.add_argument("--verb", default="holding")
    ap.add_argument("--object", dest="obj", default="an umbrella")
    ap.add_argument("--pose", default="on the head")
    ap.add_argument("--output", default=str(ROOT / "outputs/object"))
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    space = VOPSpace(base=cfg.get("vop", {}).get("base", "a full-body shot of a person standing"))
    triplet = Triplet(args.verb, args.obj, args.pose)
    occ = space.object_weights()[space.objects.index(args.obj)] if args.obj in space.objects else 0.5
    prompt = space.prompt(triplet)

    gen = build_generator(cfg, args.use_real_models)
    obj = gen.generate(prompt, triplet, occ)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "points.npy", obj["point_cloud"].numpy() if hasattr(obj["point_cloud"], "numpy") else obj["point_cloud"])
    import torch
    torch.save(obj["gaussians"], out / "object.pt")
    print(f"prompt    : {prompt}")
    print(f"backend   : {obj.get('backend')}")
    print(f"gaussians : {tuple(obj['gaussians'].shape)}")
    print(f"box_stats : {obj['box_stats']}")
    print(f"saved to  : {out}")


if __name__ == "__main__":
    main()
