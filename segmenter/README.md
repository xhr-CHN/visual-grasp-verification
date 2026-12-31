# Auxiliary Hand/Gripper Segmenter (MobileNetV3-Large LR-ASPP)

Standalone PyTorch inference code and weights-only checkpoints for the frozen auxiliary hand/gripper segmenter used in the visual grasp verification study.

## Files
- `lraspp_mobilenet_v3_large_hand_weights.pt`: Primary weights-only PyTorch `state_dict` (319 tensors, 3,218,308 parameters, ~12.5 MB; loadable with `torch.load(..., weights_only=True)`).
- `lraspp_mobilenet_v3_large_public60_weights.pt`: Public-mask branch weights-only `state_dict` trained on 60 annotated public wrist-camera frames across embodiments.
- `infer_hand_mask.py`: Standalone inference module and CLI implementing the exact preprocessing (`512x288` bilinear RGB, ImageNet normalization) and output maps (`prob_native`, `prob_18x32`, `shape_18x32`, and `soft_weight_24x24 = 0.2 + 0.8 * m`).
- `verify_segmenter.py`: Offline integrity check verifying checkpoint SHA-256, strict `weights_only=True` loading, parameter count, and deterministic CPU smoke inference.

## Usage
```bash
python segmenter/verify_segmenter.py
python segmenter/infer_hand_mask.py path/to/wrist_frame.jpg --out-npz hand_maps.npz
```
