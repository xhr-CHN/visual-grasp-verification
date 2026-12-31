# Visual readouts and motor diagnostics

[Repository home](../README.md) | [Paired comparisons](#paired-comparisons) | [Hardware](#hardware) | [Simulation](#simulation) | [Refitting](#refitting)

## Numerical replay

Run from the repository root after installing [the CPU dependencies](../requirements-replay.txt).

```bash
python extension/verify.py
```

[The verifier](verify.py) runs six scripts in a temporary copy. It compares regenerated values to the archived tables and exits on a mismatch. It works offline with no robot connection. Running the individual analyses directly writes CSV files under this directory.

## Paired comparisons

[paired.py](paired.py) reads [labels and episode indices](labels.npz), spatial predictions and held-out neural scores. Each episode stays together across the three support seeds (7, 17 and 27) during resampling. See [split assignments](splits.npz) for the corresponding folds.

| Record | Interpretation |
|---|---|
| [paired.csv](paired.csv) | Macro-F1 differences in points and flip-rate changes in percentage points. The two initialization protocols have separate Holm corrections. |
| [tradeoff.csv](tradeoff.csv) | Absolute macro-F1 and the fraction of predictions that switch during local and full opening sweeps. |

For matched initialization compare `additive` with `paired`. For the original offset runs compare `additive` with `bm`. Neural scores have support seed on the first axis and image on the second. Spatial predictions store global pooling, the grid, W6 and three sketch and shuffle pairs.

## Hardware

[hardware.py](hardware.py) reconstructs the W6 cutoff from [cached similarities and radii](sync_kernel.npz), verifies the recorded scores and fits local comparators. [stationary.py](stationary.py) analyzes the stationary motor records.

| Session | Observations | Endpoint |
|---|---|---|
| Probe A | 25 stationary readings, 24 actuated closures | Actuator response |
| Probe B | 5 empty anchors and 16 scored closures | State at closure in offline replay |
| Batch 3 | 16 online tasks with 8 retries | [Object retention after return](../online/) |

Read [per-trial predictions](hardware_predictions.csv) alongside [method scores](hardware.csv) and [paired errors](hardware_pairs.csv). LOO holds out a single closure, LOR holds out one repetition per condition and LOC holds out a full condition. K denotes kernel ridge and L denotes logistic regression. The rule `oracle_hull` uses the evaluation labels to give a retrospective ceiling. Other interval rules fit only on their training observations.

## Simulation

[sim_pairs.py](sim_pairs.py) applies shared perturbations to the [Panda records](../motor_telemetry/) and compares methods on the same seeds. See [sim_pairs.csv](sim_pairs.csv). The original summary tables use independent noise streams. The mass sweep keeps the recorded visual scores and gripper signals fixed.

To regenerate the simulator records, [simulation.py](simulation.py) requires MuJoCo 3.3.7 and an external scene archive. Set `PANDA_ARCHIVE` to the directory containing `assets`, `panda_stop` and `panda_stress`.

## Refitting

These steps require external assets. The numerical checks above use saved predictions.

1. Set `CACHE` to the directory with the frozen float16 grids named `<encoder>_2000_24x24.npy`. Encoder keys are `vjepa21`, `dinov2_vitb14`, `resnet50_l3`, `convnext_tiny` and `yolo11n`.
2. Set `META` to the aligned `dev2000_prep.npz` with foreground weights, state and fold assignments.
3. Run [refit.py](refit.py) to fit the neural heads and export predictions. [kernel_sweep.py](kernel_sweep.py) regenerates the kernel sensitivity tables.

### Extracting features from source images

[run_backbone_generality.py](run_backbone_generality.py) and [run_yolo_generality.py](run_yolo_generality.py) use `RGB_ROOT` with `droid/images` and `robomind/images`. Set `VJEPA_CHUNKS` to the original 20 token shards and `YOLO_WEIGHTS` to the YOLO11n checkpoint. Other encoders require torchvision and the DINOv2 repository and weights. Extraction scripts may download pretrained dependencies. The original grids, input maps and token shards must be supplied separately.

The cached-grid runs used an RTX 4060 Laptop GPU, PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130 and NumPy 2.4.2. Device and library versions can affect the results. Plotting requires Matplotlib.

The [plain-text instructions](README.txt) remain available for existing links.
