# Hand and gripper segmentation

[Repository home](../README.md) | [Inference code](infer_hand_mask.py) | [Integrity check](verify_segmenter.py)

The frozen MobileNetV3-Large LR-ASPP model maps a wrist-camera image to foreground probabilities and spatial pooling weights. Run the examples from the repository root after installing the [full requirements](../requirements.txt).

## Checkpoints

| Model | Training images | File |
|---|---|---|
| Primary (default) | 57 wrist images | [Primary weights](lraspp_mobilenet_v3_large_hand_weights.pt) |
| Public60 | 60 annotated frames from public wrist-camera collections | [Public60 weights](lraspp_mobilenet_v3_large_public60_weights.pt) |

Each checkpoint contains a PyTorch state dictionary. The training images are excluded. The two models have separate weights, so record which one you used.

### SHA-256

```text
03a63f475b4d5570f014dd447ddb01d0f2697c7c1e172278da402a63807c0e40  lraspp_mobilenet_v3_large_hand_weights.pt
2613837aab0f0175422bbf97225d3d217cc963c821932583223b93cd39fc5fa7  lraspp_mobilenet_v3_large_public60_weights.pt
```

## Verify the default model

```bash
python segmenter/verify_segmenter.py
```

The check validates the primary file digest, loads the 319 tensors with `weights_only=True` and checks the output shapes and ranges on a synthetic image. A successful run prints `smoke inference OK`.

## Run inference

Replace `frame.jpg` with a local RGB image. The commands use CPU by default and write separate compressed NumPy archives.

**Primary**

```bash
python segmenter/infer_hand_mask.py frame.jpg --out-npz primary_maps.npz
```

**Public60**

```bash
python segmenter/infer_hand_mask.py frame.jpg --weights segmenter/lraspp_mobilenet_v3_large_public60_weights.pt --out-npz public60_maps.npz
```

## Output maps

The input is resized to 512 x 288 using bilinear interpolation and normalized with ImageNet statistics. Array shapes below use height by width.

| Array | Shape | Meaning |
|---|---|---|
| `prob_native` | Input resolution | Foreground probability in image coordinates |
| `prob_18x32` | 18 x 32 | Coarse foreground probabilities |
| `shape_18x32` | 18 x 32 | Pooled signed log-odds after tanh |
| `soft_weight_24x24` | 24 x 24 | Pooling weight, computed as 0.2 + 0.8 times the foreground probability |

```python
import numpy as np

with np.load("public60_maps.npz", allow_pickle=False) as maps:
    print(maps["soft_weight_24x24"].shape)  # (24, 24)
```
