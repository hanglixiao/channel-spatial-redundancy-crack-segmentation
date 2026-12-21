# Data folder

This release does **not** contain any image data. Place the datasets under `data/` in the repository root with the following layout (consistent with `DATA_ROOT="data"` in `run_train.py`):

```
data/
  {dataset name}/
    train/
      images/
      labels/
    val/
      images/
      labels/
    test/
      images/
      labels/
```

Folder names must match the "Folder name" column below exactly; otherwise the corresponding experiments are skipped automatically. Multi-class datasets with colour-coded labels additionally need a `Multiple_Categories.txt` colour-map file in the dataset folder.

## How to obtain the data

The datasets used in Section 4 of the paper fall into two groups:

1. **Public datasets**: download and organize them according to the source papers in the table below, then place them in this folder using the layout above. This repository does not redistribute third-party data.
2. **Self-built datasets** (`CUMT-Crack`, stored in the folder `CUMT_Crack`, and `CUMT2533`): they are **not released with the code**. To reproduce the experiments, please contact the corresponding author of the paper.

In the paper, the original images were sliced into 256×256 tiles and split into training / validation / test sets following the procedure in Section 3.1.3. `CUMT-Crack` contains 651 tiles from 55 original images, split into 325 / 162 / 164 tiles. If you download a public dataset at its original resolution, process it in the same way before placing it here.

## Dataset overview

| Folder name | Paper section | Type | Access | Source paper (use it to locate and download the data) |
|-------------|---------------|------|--------|--------------------------------------------------------|
| `CUMT_Crack` | 4.1, 4.3.1–4.3.2, 4.4 | Self-built, binary crack; paper name `CUMT-Crack` | Contact the author | Built in this work, see Section 3.1 of the paper |
| `big_crack` | 4.3.3 | Public, binary crack | Download | L. Deng, H. Yuan, L. Long, P.-J. Chun, W. Chen, H. Chu, Cascade refinement extraction network with active boundary loss for segmentation of concrete cracks from high-resolution images, *Autom. Constr.* 162 (2024) 105410, https://doi.org/10.1016/j.autcon.2024.105410 |
| `CFD118` | 4.3.3 | Public, binary crack | Download | Y. Shi, L. Cui, Z. Qi, F. Meng, Z. Chen, Automatic road crack detection using random structured forests, *IEEE Trans. Intell. Transp. Syst.* 17 (12) (2016) 3434–3445, https://doi.org/10.1109/TITS.2016.2552248 |
| `crack410` | 4.3.3 | Public, binary crack | Download | Ç.F. Özgenel, A.G. Sorguç, Performance comparison of pretrained convolutional neural networks on crack detection in buildings, in: *Proc. 35th Int. Symp. Autom. Robot. Constr.*, 2018, pp. 693–700, https://doi.org/10.22260/ISARC2018/0094 |
| `DeepCrack` | 4.3.3 | Public, binary crack | Download | Y. Liu, J. Yao, X. Lu, R. Xie, L. Li, DeepCrack: A deep hierarchical feature learning architecture for crack segmentation, *Neurocomputing* 338 (2019) 139–153, https://doi.org/10.1016/j.neucom.2019.01.036 |
| `Tunnel200` | 4.3.3 | Public, binary crack | Download | Q. Zhou, Z. Qu, Y. Li, F. Ju, Tunnel crack detection with linear seam based on mixed attention and multiscale feature fusion, *IEEE Trans. Instrum. Meas.* 71 (2022) 1–11, https://doi.org/10.1109/TIM.2022.3184351 |
| `CUMT2533` | 4.3.4 | Self-built, multi-class defects | Contact the author | Tunnel defect dataset built in this work (crack, seepage, spalling; 2,533 image groups), see Section 4.3.4 of the paper; requires `Multiple_Categories.txt` |
| `S2DS` | 4.3.4 | Public, multi-class defects | Download | C. Benz, V. Rodehorst, Image-based detection of structural defects using hierarchical multi-scale attention, in: *DAGM Ger. Conf. Pattern Recognit.*, Springer, Cham, 2022, pp. 337–353, https://doi.org/10.1007/978-3-031-16788-1_21; requires `Multiple_Categories.txt` |

Note: the bibliographic information above matches the reference list of the paper and is given only to identify the origin of each dataset; download links and licence terms are those published by the original authors.

## Minimal self-check

Make sure, for example, that:

- `data/CUMT_Crack/train/images/` exists (containing `.jpg` / `.png` files)
- the matching `train/labels/`, `val/` and `test/` folders are complete
- for the multi-class tasks, `data/CUMT2533/Multiple_Categories.txt` and `data/S2DS/Multiple_Categories.txt` exist

Once the data are in place, run the `experiments/sec4_*.py` scripts from the repository root to start training.
