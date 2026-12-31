"""Standalone inference module for the frozen 2-class MobileNetV3-Large LR-ASPP hand segmenter.

Provides the exact preprocessing, 18x32 probability and signed log-odds shape descriptors,
and 24x24 soft foreground pooling weights (w = 0.2 + 0.8 * m) used throughout the paper.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / 'lraspp_mobilenet_v3_large_hand_weights.pt'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_hand_segmenter(weights_path=None, device='cpu'):
    """Construct the 2-class MobileNetV3-Large LR-ASPP model and load sanitized state_dict."""
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
    for attr in ('low_classifier', 'high_classifier'):
        conv = getattr(model.classifier, attr)
        setattr(model.classifier, attr, nn.Conv2d(conv.in_channels, 2, kernel_size=1))
    ckpt_path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def predict_hand_maps(image, model, device='cpu'):
    """Run exact paper preprocessing (512x288 bilinear RGB) and extract mask/shape/weight maps.

    Args:
        image: PIL.Image (RGB) or path to an image file.
        model: eval-mode segmenter returned by build_hand_segmenter().
        device: torch device string or torch.device.

    Returns:
        dict with numpy float32 arrays:
          - prob_native: (H, W) foreground hand probability in [0, 1] at native image resolution
          - prob_18x32: (18, 32) pooled foreground probability map
          - shape_18x32: (18, 32) pooled signed log-odds shape map tanh(logit_1 - logit_0)
          - soft_weight_24x24: (24, 24) soft pooling weights w_i = 0.2 + 0.8 * m_i on V-JEPA/DINOv2 grid
    """
    pil_im = Image.open(image).convert('RGB') if not isinstance(image, Image.Image) else image.convert('RGB')
    w_nat, h_nat = pil_im.size
    arr = np.asarray(pil_im.resize((512, 288), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0)
    mu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    sd = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    logits = model.classifier(model.backbone((x - mu) / sd))  # (1, 2, 36, 64)
    prob_low = logits.softmax(dim=1)[:, 1:2]
    shape_low = (logits[:, 1:2] - logits[:, 0:1]).tanh()

    prob_18x32 = F.adaptive_avg_pool2d(prob_low, (18, 32))
    shape_18x32 = F.adaptive_avg_pool2d(shape_low, (18, 32))
    soft_weight_24x24 = 0.2 + 0.8 * F.interpolate(
        prob_18x32, size=(24, 24), mode='bilinear', align_corners=False
    )
    prob_native = F.interpolate(
        logits, size=(h_nat, w_nat), mode='bilinear', align_corners=False
    ).softmax(dim=1)[0, 1]

    return {
        'prob_native': prob_native.cpu().numpy().astype(np.float32),
        'prob_18x32': prob_18x32[0, 0].cpu().numpy().astype(np.float32),
        'shape_18x32': shape_18x32[0, 0].cpu().numpy().astype(np.float32),
        'soft_weight_24x24': soft_weight_24x24[0, 0].cpu().numpy().astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description='Run frozen MobileNetV3-Large LR-ASPP hand segmenter.')
    parser.add_argument('image', type=Path, help='Input RGB wrist-camera image path')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Path to sanitized weights .pt file')
    parser.add_argument('--out-npz', type=Path, default=None, help='Optional output .npz path for extracted maps')
    parser.add_argument('--device', type=str, default='cpu', help='Torch device (cpu or cuda:0)')
    args = parser.parse_args()

    model = build_hand_segmenter(args.weights, device=args.device)
    out = predict_hand_maps(args.image, model, device=args.device)
    fg_frac = float((out['prob_native'] > 0.5).mean())
    print(
        f'prob_native={out["prob_native"].shape} fg_frac(>0.5)={fg_frac:.4f} '
        f'soft_weight_24x24=[{out["soft_weight_24x24"].min():.4f}, {out["soft_weight_24x24"].max():.4f}]'
    )
    if args.out_npz is not None:
        np.savez_compressed(args.out_npz, **out)


if __name__ == '__main__':
    main()
