# When Does Vision Help Robotic Grasp Verification?

Official code, trained auxiliary hand-segmenter weights, and standalone numerical replay artifacts for:

> **When does vision help robotic grasp verification? Spatial cues, gripper state and decision cost**  
> Haoran Xiao, Zehao Li, and Peishun Liu  
> Faculty of Information Science and Engineering, Ocean University of China

## Overview

This repository provides the reproducible evaluation suite and pretrained auxiliary hand-segmentation models accompanying our manuscript:

- **Spatial correspondence & cross-architecture generality (`extension/`, `generality/`)**: Width-matched signed-permutation sketch controls, fixed-image opening interventions, and matched-initialization base-mass-decoupled (`_bm`) pooling across five frozen vision families (`V-JEPA 2.1`, `DINOv2`, `ResNet-50`, `ConvNeXt-Tiny`, `YOLO11n`) and trainable neural readout heads.
- **Matched proprioceptive baselines & decision cost (`opening/`, `state/`, `sensitivity/`, `consistency/`)**: Paired comparisons of visual readouts against opening, end-effector position, and 45 matched state-kernel configurations on `DROID`, `RoboMIND`, and `Berkeley UR5`, including 5:1 asymmetric error cost, recall-floor attribution, and break-even overhead sweeps.
- **Multi-dimensional motor telemetry & physical hardware replay (`motor_telemetry/`, `physical/`, `online/`, `camera/`, `comparison/`, `audit/`)**: MuJoCo Franka Panda motor/arm-torque telemetry under shared noise, plus mechArm 270 Pi closed-loop trials (Batches 1–3) and 7-servo diagnostic probes (Probes A and B).
- **Frozen auxiliary hand segmenter (`segmenter/`)**: Sanitized weights-only MobileNetV3-Large LR-ASPP checkpoints (both the primary segmenter and the public-mask branch) with standalone PyTorch inference and integrity checks.

## Installation

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

CPU-only replay scripts (`audit/`, `opening/`, `state/`, `sensitivity/`, `consistency/`, `extension/`) require only `numpy`, `pandas`, `scipy`, and `scikit-learn`. Running `segmenter/` inference additionally uses `torch`, `torchvision`, and `pillow`.

## Quick Verification

Run any verification suite from the repository root:

```bash
# 1. Cross-architecture, matched-initialization neural heads, hardware probes & shared-noise simulation
python extension/verify.py

# 2. Physical closed-loop audit (Batches 1-3) and camera-pose calibration replay
python audit/replay.py

# 3. Multi-embodiment opening controls and synthetic log-norm derivative check
python opening/replay.py

# 4. Matched state-kernel comparisons, 45-config sensitivity & 1,350-pair consistency checks
python state/analyze.py
python sensitivity/controls.py
python sensitivity/paired.py
python consistency/replay.py

# 5. Auxiliary hand segmenter checkpoint integrity and CPU smoke inference
python segmenter/verify_segmenter.py
```

## External Datasets & Pretrained Encoders

Raw third-party RGB videos and third-party foundation-model weights are not mirrored here. All public datasets (`XR1`, `DROID`, `RoboMIND`, `Berkeley UR5`) and pretrained encoders (`V-JEPA 2.1`, `DINOv2`, `ResNet-50`, `ConvNeXt-Tiny`, `YOLO11n`) can be obtained directly from their official upstream releases cited in the paper. See `extension/README.txt` for instructions on regenerating visual feature grids from raw frames.

## Citation

If you find this code or analysis useful, please cite:

```bibtex
@misc{xiao2026graspverification,
  title  = {When does vision help robotic grasp verification? Spatial cues, gripper state and decision cost},
  author = {Xiao, Haoran and Li, Zehao and Liu, Peishun},
  year   = {2026},
  url    = {https://github.com/xhr-CHN/visual-grasp-verification}
}
```

## License

This repository is released under the [MIT License](LICENSE).
