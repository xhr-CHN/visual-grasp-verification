"""Offline integrity and smoke verification for the released MobileNetV3-Large LR-ASPP hand segmenter."""
from pathlib import Path
import hashlib
import re
import numpy as np
import torch
from PIL import Image

from infer_hand_mask import DEFAULT_WEIGHTS, build_hand_segmenter, predict_hand_maps

EXPECTED_SHA256 = '03a63f475b4d5570f014dd447ddb01d0f2697c7c1e172278da402a63807c0e40'
EXPECTED_TENSORS = 319


def main():
    weights_path = DEFAULT_WEIGHTS
    raw = weights_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_SHA256, f'Weight SHA-256 mismatch: {sha} != {EXPECTED_SHA256}'

    # Ensure the serialized checkpoint contains only model state_dict tensors
    leaked = re.findall(
        rb'training_episodes|pixel_sample_ids|source_split_sha256|init_sha256',
        raw,
        re.IGNORECASE,
    )
    assert not leaked, f'Unexpected metadata strings in checkpoint: {leaked[:5]}'

    sd = torch.load(weights_path, map_location='cpu', weights_only=True)
    assert isinstance(sd, dict) and len(sd) == EXPECTED_TENSORS
    assert all(isinstance(v, torch.Tensor) for v in sd.values())

    model = build_hand_segmenter(weights_path, device='cpu')
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 3_218_308, f'Unexpected parameter count: {n_params}'

    # Deterministic synthetic image smoke check (zero external dataset files required)
    rng = np.random.default_rng(7)
    im = Image.fromarray(rng.integers(0, 256, size=(288, 512, 3), dtype=np.uint8))
    out = predict_hand_maps(im, model, device='cpu')
    assert out['prob_native'].shape == (288, 512)
    assert out['prob_18x32'].shape == (18, 32)
    assert out['shape_18x32'].shape == (18, 32)
    assert out['soft_weight_24x24'].shape == (24, 24)
    assert np.isfinite(out['prob_native']).all()
    assert 0.0 <= float(out['prob_native'].min()) <= float(out['prob_native'].max()) <= 1.0
    assert 0.2 - 1e-6 <= float(out['soft_weight_24x24'].min()) <= float(out['soft_weight_24x24'].max()) <= 1.0 + 1e-6

    print(
        f'Verified MobileNetV3-Large LR-ASPP hand segmenter '
        f'({n_params:,} params, {len(sd)} tensors, sha256={sha[:16]}..., smoke inference OK).'
    )


if __name__ == '__main__':
    main()
