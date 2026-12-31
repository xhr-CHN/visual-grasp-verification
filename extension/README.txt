Extension analysis and reproducibility

From the extracted Resource2 directory run python extension/verify.py.
Python 3.13, NumPy 2.5.3, pandas 2.3.3 and SciPy 1.16.2 were used for CPU checks.
The script runs paired.py, hardware.py, sim_pairs.py and stationary.py in a
disposable copy, compares the outputs and checks the archived simulation tables.
Standalone runs of each script write in the extension folder. Use a working copy.

S121-S122: paired.py reads labels.npz, *_space_*.npz and the neural predictions
for each held-out split. Labels are in image order with dataset and anonymized
episode indices. Score axes are support seed (7,17,27) and image. Spatial rows
are global, grid, W6 and three sketch/shuffle pairs. The matched-initialization
comparison uses additive vs paired. The original offset comparison uses
additive vs bm. F = macro-F1 points. flip = percentage-point change. paired.csv
reports original and matched Holm families separately. tradeoff.csv includes
absolute local and full flips. Support and fold assignments are in splits.npz.

S123-S124: hardware.py reconstructs the W6 cutoff from normalized similarities
and radii in sync_kernel.npz. It checks logged scores and fits local comparators.
Probe A is the 25-record stationary session, with 24 actuated closures. Probe B
is a different session with five initial empty anchors and 16 scored closures.
These are not the earlier Batch 3 live tasks. See hardware_predictions.csv,
hardware.csv and hardware_pairs.csv. LOO = hold out one trial, LOR = hold out
one repetition from every condition, LOC = omit a whole condition. K and L
denote kernel ridge and logistic fits. The hull comparator uses training data
only except for oracle_hull, a descriptive ceiling. The column names for the
original recordings are retained for cross-reference. Frames are identifiers,
not required local files. The hardware experiments use no robot connection.

S125: sim_pairs.py shares measured-state perturbations across comparisons.
The original output tables use independent streams. Recreate raw Panda tables
using simulation.py with MuJoCo 3.3.7 and PANDA_ARCHIVE pointing to the folder
containing assets, panda_stop and panda_stress. This folder is in the internal
archive at resource2/reviewer/v80. It is external to the numerical supplement.
The vision scores and gripper signals in the mass sweep are fixed references.

Optional GPU rebuild (not required for score replay):
Set CACHE to a directory containing the five frozen *_2000_24x24.npy grids
(vjepa21, dinov2_vitb14, resnet50_l3, convnext_tiny, yolo11n) in float16.
Set META to the original dev2000_prep.npz with aligned weights, state and folds.
These large grids, historical maps and private segmenter are not distributed
in the submission. refit.py trains the neural heads and exports spatial and
neural predictions. kernel_sweep.py regenerates the KRR sensitivity tables.
For a fresh extraction run run_backbone_generality.py then run_yolo_generality.py
with RGB_ROOT containing droid/images and robomind/images, VJEPA_CHUNKS pointing
to the original 20 token shards and YOLO_WEIGHTS to the YOLO11n weights.
The other encoders require torchvision and the original DINOv2 repository
and checkpoints. These scripts can retrieve pretrained dependencies if absent.
No private imagery is included. Cached-grid runs used an RTX 4060 Laptop GPU,
PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130, NumPy 2.4.2. Exact numerical
identity may depend on device and library versions. Plot scripts are optional
and need matplotlib. The analysis is retrospective; no deployment is performed.
