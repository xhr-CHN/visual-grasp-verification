# When does vision help robotic grasp verification?

**Spatial cues, gripper state and decision cost**

Haoran Xiao, Zehao Li and Peishun Liu, Ocean University of China

[Quick start](#quick-start) | [Experiment guide](#experiment-guide) | [Hand segmentation](segmenter/README.md) | [Citation](#citation)

A gripper can stop against an obstruction or close around a thin object. Both readings can look like a successful grasp. We compare what a camera adds to gripper opening, tool position and motor signals, and measure how verification errors affect retries.

## Quick start

To check the recorded physical trials, clone the repository and run the following commands in a fresh Python environment. The numerical checks use the archived records and run on CPU.

```bash
git clone https://github.com/xhr-CHN/visual-grasp-verification.git
cd visual-grasp-verification
python -m pip install -r requirements-replay.txt
python audit/replay.py
```

A successful run prints `Audit verified` with 121 checks, 119 correct overall and 87 of 88 first checks correct for the opening midpoint. The script runs the comparison in a temporary copy and writes [audit/overlap.csv](audit/overlap.csv).

For the paired visual, hardware and simulation checks, run:

```bash
python extension/verify.py
```

The verifier works in a temporary copy and compares the regenerated tables with the archived values. Look for `Verified cached predictions` in the final line. Neither check requires a robot, GPU or source videos.

## Experiment guide

Run commands from the repository root, in the order shown within each row. The analysis scripts below regenerate files in their own directories. Use a working copy if you want to preserve the original CSVs.

| Question | Reference | Command or input | Results |
|---|---|---|---|
| How does pooling affect fixed-image decisions? | Table 5, Fig. 8, S121-S122 | [Paired predictions](extension/), `python extension/paired.py` | [Paired contrasts](extension/paired.csv), [F1 and flip rates](extension/tradeoff.csv) |
| What can opening alone predict? | S96 | `python opening/replay.py` | [Opening controls](opening/summary.csv) |
| What does vision add beyond opening and position? | Table 6, S98-S101 | `python state/fit.py` then `python state/analyze.py` | [Metrics](state/metrics.csv), [paired intervals](state/intervals.csv) |
| Does the result depend on the state kernel? | S103-S104 | `python sensitivity/controls.py` then `python sensitivity/paired.py` | [Grid](sensitivity/grid.csv), [adjusted tests](sensitivity/tests.csv) |
| How often do gains persist across support sets? | S108-S111 | `python consistency/replay.py` | [Per-bank counts](consistency/bank_consistency.csv), [extra cost](consistency/overhead.csv) |
| What happened during physical retries? | Table 9, Fig. 13 | `python audit/replay.py` | [Trial logs](physical/), [online checks](online/), [policy comparisons](comparison/) |
| How do camera changes affect calibration? | Fig. 15 | `python camera/replay.py` | [Camera replay](camera/) |
| How do the sensors compare on the same closures? | Fig. 14, S123-S124 | `python extension/hardware.py` | [Hardware decisions](extension/hardware.csv), [paired errors](extension/hardware_pairs.csv) |
| What changes under simulated motor noise? | Fig. 12, S125 | `python extension/sim_pairs.py` | [Seed-level comparisons](extension/sim_pairs.csv) |

The [extension guide](extension/README.md) describes inputs, outputs and optional training steps. The [segmenter guide](segmenter/README.md) covers both checkpoints and CPU inference.

## Data and dependencies

We tested the numerical replay with Python 3.13, NumPy 2.5.3, pandas 2.3.3, SciPy 1.16.2 and scikit-learn 1.8.0.

The numerical replay uses stored predictions, labels, state readings and compact kernel matrices. Rebuilding image features requires separate datasets and pretrained encoders. The four public collections are XR1, DROID, RoboMIND and Berkeley UR5. Raw training images and third-party backbone weights are excluded.

For segmentation, install the [full dependencies](requirements.txt) in a separate environment and run the offline check:

```bash
python -m pip install -r requirements.txt
python segmenter/verify_segmenter.py
```

## Reproducing a specific revision

The [original numerical release](https://github.com/xhr-CHN/visual-grasp-verification/tree/ed027cd6bc6836dc53f7086c5863ddafef9bbc33) contains the same analysis scripts, scores and checkpoints. To inspect that snapshot, run `git switch --detach ed027cd6bc6836dc53f7086c5863ddafef9bbc33` in a clean clone.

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

See the [MIT license](LICENSE) for the repository code. The [checkpoint notes](segmenter/README.md#checkpoints) identify the two weight files. Consult the upstream terms for external datasets and pretrained models.
