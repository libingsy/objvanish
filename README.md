<div align="center">
<h2 align="center">OBJVanish: Prompt-Driven Generation of Physically Realizable 3D LiDAR-Invisible Objects</h2>
<h3 align="center">ICML 2026</h3>

Bing Li, Wuqi Wang, Yanan Zhang, Jingzheng Li, Haigen Min, Wei Feng, Xingyu Zhao, Jie Zhang, Qing Guo

</div>

**OBJVanish** optimises a discrete **verb–object–pose (VOP)** text prompt so that
a text-to-3D generator (LGM / Gaussian Splatting) produces a human–object
composition that is **invisible to LiDAR-based 3D object detectors**, in CARLA
simulation and in the real world. The method trains no network: the generator
and the detectors stay frozen, and only the discrete prompt is optimised with a
Gumbel-Softmax relaxation driven by a surrogate detector's confidence.

[[Paper](https://proceedings.mlr.press/v306/li26he.html)]

> This code is for evaluating and improving the robustness of LiDAR perception
> in autonomous driving. Use it only on detectors you are authorised to test.

## Abstract

LiDAR-based 3D object detectors are fundamental to autonomous driving, where
missed detections pose severe safety risks. While adversarial attacks are
crucial for evaluating the robustness of these detectors, existing point-level
perturbation methods rarely cause complete object disappearance and prove
difficult to implement in physical environments. We introduce OBJVanish, a
prompt-driven text-to-3D adversarial generation framework that enables
physically realizable attacks by generating 3D object models that are
effectively invisible to LiDAR-based 3D object detectors. We first conduct a
systematic empirical study of detection vulnerability in LiDAR-based 3D object
detectors, revealing multi-object compositions as the dominant factor. Based on
this analysis, the proposed framework iteratively refines text prompts —
optimizing verbs, objects, and poses — to generate LiDAR-invisible pedestrian
instances as representative vulnerable road users under physical constraints. To
ensure realizability, the framework operates over a curated pool of
representative real-world 3D object models and restricts generation to their
valid combinations. Extensive experiments show that OBJVanish consistently
evades six state-of-the-art (SOTA) LiDAR-based 3D object detectors in both
simulation and real-world physical settings, exposing critical vulnerabilities
in safety-critical detection systems.

## Quick start

The whole prompt-optimisation loop runs **on CPU in seconds** with a lightweight
analytic generator and a differentiable surrogate detector, so the pipeline can
be exercised without CARLA, KITTI or any detector weights — no GPU required.

```bash
conda activate lgm          # any env with torch, numpy, pyyaml
python scripts/run_attack.py --config configs/default.yaml
python -m unittest discover -s tests
```

Expected: a plain standing pedestrian is detected (benign DSR ≈ 1.0), and the
optimiser converges to an evasive composition such as *"pushing a wheelchair in
front of the body"* (ASR = 1.0) — the paper's headline example (Fig. 5).

Generate one composition:

```bash
python scripts/generate_object.py --verb holding --object "an umbrella" --pose "on the head"
```

Outputs land in `outputs/<experiment.name>/`: `history.json` (every evaluated
triplet, its loss and ASR) and `summary.json` (benign DSR, best prompt, per-
detector ASR, final VOP distributions).

## Full pipeline (GPU)

Fill in the paths in [`configs/full.yaml`](configs/full.yaml) and run with
`--use_real_models`:

```bash
conda activate lgm
python scripts/run_attack.py --config configs/full.yaml --use_real_models
```

This needs a GPU and:
* **Generator**: LGM weights + MV-Adapter (SDXL T2MV / I2MV).
* **Detectors**: [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) installed
  with its CUDA ops, and a checkpoint per detector — PointRCNN, IA-SSD (point),
  SAFDNet, VoxelNeXt (voxel), HEDNet, PDV (point-voxel) — listed under
  `detectors.models` in `full.yaml`.
* **Scenes**: real CARLA (KITTI sensor config) or KITTI sweeps loaded with
  `scene/carla_scene.py::SceneProvider.frame_from_points`.

During optimisation the gradient flows through a **differentiable surrogate**
detector (`detectors/surrogate.py`) — the paper's white-box surrogate — while
evaluation (DSR/ASR) uses the real OpenPCDet detectors. That is the paper's
white-box → black-box transfer setting (Sec 5.1).

## Layout

```
objvanish/
├── prompts/vop.py          # VOP space (637 combinations)
├── optim/
│   ├── gumbel.py           # learnable logits + Gumbel-Softmax (Eq. 5)
│   └── attack.py           # Algorithm: sample → L_adv → Adam; realise & score
├── detectors/
│   ├── loss.py             # L_adv, 3D/BEV IoU matching (Eq. 3-4)
│   ├── surrogate.py        # differentiable surrogate detector + frozen text encoder
│   └── openpcdet.py        # OpenPCDet wrapper (6 LiDAR detectors)
├── generators/             # AnalyticGenerator + LGMGenerator (MV-Adapter + LGM)
├── scene/                  # synthetic + real Velodyne sweeps, LiDAR insertion
├── eval/metrics.py         # DSR / ASR
├── render/                 # 3D Gaussian rasteriser
├── utils/                  # device, seeds, geometry, images
├── configs/{default,full}.yaml
├── scripts/{run_attack,generate_object}.py
└── tests/test_units.py
```

## Citation

If you find OBJVanish useful in your research, please cite:

```bibtex
@InProceedings{pmlr-v306-li26he,
  title     = {{OBJV}anish: Prompt-Driven Generation of Physically Realizable 3{D} {L}i{DAR}-Invisible Objects},
  author    = {Li, Bing and Wang, Wuqi and Zhang, Yanan and Li, Jingzheng and Min, Haigen and Feng, Wei and Zhao, Xingyu and Zhang, Jie and Guo, Qing},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {71068--71080},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/li26he.html}
}
```

## Acknowledgment

OBJVanish builds on these excellent open-source projects:

* [MV-Adapter](https://github.com/huanngzh/MV-Adapter)
* [LGM](https://github.com/3DTopia/LGM)
* [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)

## License

Released under the [MIT License](LICENSE).
