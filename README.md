# A channel–spatial redundancy constraint method for deep learning crack segmentation

This repository contains the source code for the paper **A channel–spatial redundancy constraint method for deep learning crack segmentation**.

The source code is at https://github.com/hanglixiao/channel-spatial-redundancy-crack-segmentation.

The method adds a training-only channel–spatial (CS) redundancy constraint to the encoder of a crack segmentation network. The implementation of the feature redundancy measure (FRM) and the CS redundancy loss follows Section 2 of the paper. The scripts under `experiments/` reproduce the training experiments in Section 4.

## Environment

The paper experiments used the following local configuration:

| Item | Value |
|------|-------|
| CPU | Intel(R) Xeon(R) CPU @ 2.00GHz |
| GPU | NVIDIA Tesla P100 |
| CUDA | 12.1 |
| PyTorch | 2.1.2 |
| Python | 3.10 |
| Batch size | 8 |
| Epochs | 200 |
| Optimizer | Adam |
| Learning rate | 1e-3 |

Install the Python dependencies with:

```bash
cd <repository root>
pip install -r requirements.txt
```

A CUDA GPU is recommended. Public datasets must be downloaded from the source papers listed in [`data/README.md`](data/README.md). The self-built datasets `CUMT-Crack` and `CUMT2533` will not be redistributed in this repository; they can be obtained by contacting the corresponding author of this paper. The same file describes the folder layout. In the code, the `CUMT-Crack` folder is named `CUMT_Crack`.

The hyperparameter search records used for the paper are in [`hyperparameter_tuning_records.pdf`](hyperparameter_tuning_records.pdf).

## Method and common protocol

An FRM is attached to the output of every encoder stage (4 stages + the bottleneck) and computes two kinds of redundancy:

- **Channel redundancy c**: the feature map is adaptively average-pooled to 16×16, and the mean absolute Pearson correlation coefficient over all channel pairs is taken;
- **Spatial redundancy s**: the feature map is divided into a 4×4 grid, and the mean Pearson |r| is taken over the grid-cell pairs whose Chebyshev distance is ≥ 2. For a 4×4 grid there are 120 pairs; the 42 adjacent pairs are excluded and 78 pairs are kept.

CS redundancy loss \(L_{CS} = \alpha \cdot L_C + (1-\alpha) \cdot L_S\), where \(L_C\) and \(L_S\) are the mean channel and spatial redundancies over the five encoder stages. The total training loss is \(L = (1-w) L_{seg} + w L_{CS}\). The CS term is used only during training and is removed at inference.

All experiment scripts share [`experiments/_protocol.py`](experiments/_protocol.py):

| Item | Value |
|------|-------|
| Spatial grid `NUM_PATCHES` / minimum distance `SPATIAL_MIN_DIST` | 16 (4×4) / 2 |
| Channel pooling `CHANNEL_POOL` | 16 (16×16, average pooling) |
| Redundancy weight `COR_WEIGHT` (w) | 0.1 (the Focal configuration in Section 4.3.1 is additionally tested with 0.02) |
| Optimizer | Adam, lr = 1e-3 |
| Batch size / epochs / seed | 8 / 200 / 42 |
| Model selection | epoch with the best validation IoU |

**Selecting α**: every CS setting is trained once for each α ∈ {0.3, 0.4, 0.5, 0.6, 0.7}; the run with the highest validation IoU (`best_val_iou` in `summary.txt`) is selected and its test-set metrics are reported. After a script finishes, it writes `alpha_selection.csv` to the report folder and builds the Baseline vs. Proposed comparison table from the runs with the selected α. CS run folders are named like `CUMT_Crack_cs_dice_w0.1_a0p6` (`a0p6` means α = 0.6).

α = 0.1/0.2/0.8/0.9 are not scanned: the other branch would then carry a weight of only 0.1–0.2 and the joint constraint would degenerate into a single-dimension constraint. Single-dimension constraints are studied separately as Baseline + C and Baseline + S. Restricting α to 0.3–0.7 keeps both constraint weights at no less than 0.3.

## Sections and scripts

Run all commands from the repository root:

| Paper section | Command | Content |
|---------------|---------|---------|
| 4.1.1 | `python experiments/sec4_1_1_spatial_grid.py` | Spatial branch only, grid 4×4 / 8×8 / 16×16 |
| 4.1.2 | `python experiments/sec4_1_2_ablation.py` | Baseline / channel / spatial / joint CS ablation |
| 4.2 | mechanism analysis | Effective rank and channel-equivalence analysis of trained encoder features |
| 4.3.1 | `python experiments/sec4_3_1_loss_compat.py` | BCE / Dice+BCE / Dice / Focal / Tversky / Focal-Tversky |
| 4.3.2 | `python experiments/sec4_3_2_architectures.py [architecture ...]` | Ten segmentation architectures, Baseline vs. Proposed |
| 4.3.3 | `python experiments/sec4_3_3_crack_datasets.py` | big_crack / CFD118 / crack410 / DeepCrack / Tunnel200 |
| 4.3.4 | `python experiments/sec4_3_4_multiclass.py` | CUMT2533 and S2DS, multi-class defects |
| 4.4.1 | `python experiments/sec4_4_1_module_enhancement.py` | SE / CBAM / Ghost / LAR / SCConv |
| 4.4.2 | `python experiments/sec4_4_2_auxiliary_supervision.py` | DeCov / SCD / MFD / FC-Loss |

In Section 4.4 the Baseline and Proposed results are taken directly from Section 4.1.2. Each training run writes its results to `output_sec4_*/<dataset>_<model>_<loss>_w<weight><suffix>/`, including `best_model.pt`, `summary.txt`, `evaluation_metrics.txt`, `train_history.json`, the training curves and the test-set prediction images. The summary tables and line charts of each script are written to a report subfolder under the same output root. Jobs whose dataset folder does not exist are skipped automatically.

## Single training run

[`run_train.py`](run_train.py) is the entry point for a single training run; the scripts in `experiments/` override the variables in its configuration section and then call `main()`. For debugging you can also edit the configuration section directly and run:

```bash
python run_train.py
```

Available model names (`MODEL_NAME`):

| Model name | Description |
|------------|-------------|
| `base` / `c` / `s` / `cs` | Baseline / channel redundancy only / spatial redundancy only / CS, on U-Net |
| `{architecture}_base` / `{architecture}_cs` | The ten architectures of Section 4.3.2 |
| `enh_se` / `enh_cbam` / `enh_ghost` / `enh_lar` / `enh_scc` | Section 4.4.1 module enhancement: SE, CBAM, Ghost, LAR, SCConv |
| `aux_decov` / `aux_scd` / `aux_mfd` / `aux_fcloss` | Section 4.4.2 auxiliary supervision |

## Directory layout

```
<repository root>/
  run_train.py                  # single training run
  cor_core/
    models/
      FRM.py                    # feature redundancy measure (channel / spatial Pearson redundancy)
      unet_cor.py               # U-Net backbone with FRMs
      base.py C_FC.py S_FC.py CS_FC_1.py   # Baseline / C / S / CS
      backbone_cor*.py          # wrappers attaching FRMs to the Section 4.3.2 architectures
      enh_*.py aux_*.py         # Section 4.4 comparison methods
      other_methods/            # modules and losses of the Section 4.4 comparison methods
    train/                      # training loops (with the redundancy loss)
    losses/                     # six segmentation losses
    dataset.py predict.py evaluate.py metrics.py colormap.py
    experiment.py exp_runner.py ablation_report.py
  models/                       # original implementations of the ten Section 4.3.2 architectures + registry.py
  experiments/                  # experiment scripts for each section of Section 4 + _protocol.py
  data/README.md
  hyperparameter_tuning_records.pdf  # hyperparameter search records used for the paper
```

## Citation

If you use this code, please cite:

```
A channel–spatial redundancy constraint method for deep learning crack segmentation.
```
