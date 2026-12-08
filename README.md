# CIFAR-10

Homework 3 – Machine Learning & Neural Networks for Neuroscience, Bar-Ilan University.
Authors: Mahima Chaudhary, Mariya Zastenskaya

This repository studies how network architecture affects learning, performance, interpretability and generalization on CIFAR-10 (50,000 training / 10,000 test images, 32×32×3, 10 classes). All models are implemented in PyTorch.

## Repository structure

| Path | Description |
|---|---|
| `common.py` | Shared code: data loading and normalization, `MLP` and `CNN` model classes, training and evaluation loops (with optional per-epoch checkpoints) |
| `augment.py` | Batched random augmentation (random crop, rotation, zoom/resize, horizontal/vertical flip), used in Tasks 3–4 |
| `task1_cnn_vs_mlp.py` | **Task 1.** Hyperparameter search, 5-fold cross-validation, test evaluation, efficiency comparison, weight visualization |
| `task2_overfitting.py` | **Task 2.** Small vs large CNN, overfitting-onset detection, dropout vs weight decay |
| `task3_augmentation.py` | **Task 3.** Visualization of each augmentation, CNN retrained with augmentation, confusion matrices, robustness to transformed test images |
| `task4_creativity.py` | **Task 4.** Hybrid CNN + MLP network (Conv-Mixer): architecture drawing, training, ablation, comparison with the MLP and CNN, token-mixing visualization |
| `results_task1/` | Figures, `summary.json`, `hyperparam_search.csv`, `histories.json`, trained weights |
| `results_task2/` | Figures, `summary.json`, `histories.json` |
| `results_task3/` | Figures, `summary.json`, training histories, trained weights |
| `results_task4/` | Figures, `summary.json`, training histories, trained weights |
| `report/` | Final PDF report |
| `requirements.txt` | Python dependencies |

## Setup and running

```bash
pip install -r requirements.txt
python task1_cnn_vs_mlp.py --quick    # tiny debug run (about 1 minute)
python task1_cnn_vs_mlp.py            # full run
python task2_overfitting.py --quick
python task2_overfitting.py           # full run
python task3_augmentation.py --quick
python task3_augmentation.py          # full run (baseline = the saved Task 1 CNN)
python task4_creativity.py --quick
python task4_creativity.py            # full run (needs results_task1/, uses results_task3/ if present)
```
With `--quick`, Tasks 3–4 write to `results_task3_quick/` and `results_task4_quick/`, so the real results are not overwritten. Tasks 3–4 also accept `--runs <names>` (train only some models), `--plot_only` (figures from saved results) and `--ckpt_dir <dir>` (save a checkpoint every epoch and resume an interrupted run).

CIFAR-10 is downloaded automatically into `./data/` on the first run. All results were produced on a Google Colab T4 GPU. A GPU is strongly recommended: on a CPU the full runs of Tasks 3–4 take hours. Seeds are fixed (`set_seed(0)`), but GPU nondeterminism can cause small run-to-run differences.

## Task 1: CNN vs MLP

- **MLP:** flatten (3072) → 2–3 hidden ReLU layers → 10 outputs.
- **CNN:** 3 blocks of (3×3 conv + BatchNorm + ReLU + 2×2 max-pool) → FC → FC(10) (5 layers).
- **Protocol:** grid search (24 MLP and 24 CNN configurations; 10 epochs; 45k/5k split), then stratified 5-fold CV of the best configuration, then a final 20-epoch run on all 50k training images, evaluated once on the test set.

| | MLP | CNN |
|---|---|---|
| 5-fold CV accuracy | 55.5% ± 0.3 | 77.7% ± 1.0 |
| Test accuracy | 57.0% | 78.9% |
| Parameters | 3.68M | 0.90M |
| Weights size | 14.7 MB | 3.6 MB |
| Seconds / epoch (T4) | 0.71 | 4.5 |

The CNN is about 22 points more accurate with about 4× fewer parameters, but about 6× slower per epoch. The weight visualizations are in `results_task1/fig_mlp_weights.png`, `fig_mlp_class_templates.png` and `fig_cnn_filters.png`.

## Task 2: Overfitting

A small CNN (156k parameters) and a large CNN (5.35M parameters) were trained for 40 epochs with Adam at a constant learning rate (45k/5k train/validation split, no BatchNorm). Overfitting onset is defined as the epoch of minimum validation loss, confirmed once validation loss stays more than 2% above its running minimum for 3 consecutive epochs. A second criterion is a train–validation accuracy gap above 10%.

| Model | Onset epoch | Final gap | Final / min val loss | Test acc |
|---|---|---|---|---|
| Small CNN | 12 | 26.9% | 2.9× | 70.1% |
| Large CNN | 5 | 22.2% | 2.8× | 77.4% |
| Large + dropout (0.5) | 13* | 14.8% | 1.04× | 83.0% |
| Large + weight decay (5e-4) | 10 | 20.0% | 1.6× | 78.7% |

\*With dropout, validation loss never diverges; the criterion fires on small fluctuations. See the report.

Dropout was the more effective remedy here. Weight decay mainly shrinks the weight norm (136 → 34), while dropout acts on activations.

## Task 3: Data augmentation

Random crop (pad 4 + crop 32), rotation (±15°), zoom (×0.9–1.2), horizontal and vertical flip, implemented as one random affine warp per image and applied on the fly to every training batch (`augment.py`). The CNN of Task 1 was retrained with exactly the same architecture, hyperparameters and 20 epochs; the baseline is the saved Task 1 CNN.

|  | No augmentation (Task 1) | Augmentation | Augmentation + vertical flip |
|---|---|---|---|
| Test accuracy (last epoch) | 78.9% | 80.5% | 73.2% |
| Test accuracy (mean of last 5 epochs) | 79.4% | 81.2% | 73.9% |
| Training accuracy (last epoch) | 97.7% | 84.7% | 76.0% |
| Gap (train − test accuracy) | 18.8% | 4.2% | 2.8% |
| Test loss: minimum / last epoch | 0.64 / 1.22 | 0.54 / 0.61 | 0.72 / 0.82 |
| Accuracy on shifted test images (4, 4 px) | 56.5% | 77.5% | 70.5% |
| Accuracy on rotated test images (15°) | 66.7% | 79.3% | 73.7% |
| Accuracy on zoomed test images (×1.2) | 64.8% | 82.4% | 75.8% |
| Accuracy on vertically flipped test images | 31.8% | 35.5% | 73.1% |

Augmentation removes most of the overfitting (the train–test gap drops from 18.8% to 4.2% and the test loss no longer rises), improves the test accuracy by about 1.6–1.8 points, and makes the network robust to the transformations it was trained on. A vertical flip does not occur in real CIFAR-10 images (objects are never upside down): the models trained without it fail on upside-down test images, and training with it makes the network robust to them but costs about 7 points of accuracy on normal images.

## Task 4: Hybrid CNN + MLP network (Conv-Mixer)

A 2-block CNN stem (3×3 conv, 64 and 128 channels) turns the image into an 8×8 grid of local features; the 64 grid positions are treated as tokens and processed by 4 MLP-Mixer blocks (token-mixing MLP across positions, channel-mixing MLP across features), followed by global average pooling and a linear classifier. Ablation: the same network without the token-mixing MLPs. The hybrid was also trained with the augmentation of Task 3. Architecture drawing: `results_task4/fig1_architecture.png`.

|  | MLP (Task 1) | CNN (Task 1) | Conv-Mixer | Conv-Mixer without token mixing |
|---|---|---|---|---|
| Test accuracy (last epoch) | 57.0% | 78.9% | 77.5% | 75.7% |
| Test accuracy (mean of last 5 epochs) | 56.9% | 79.4% | 77.4% | 75.2% |
| With augmentation: last epoch / mean of last 5 | – | 80.5% / 81.2% | 82.0% / 80.5% | – |
| Training accuracy (last epoch) | 82.0% | 97.7% | 98.3% | 94.9% |
| Parameters | 3,676,682 | 897,418 | 672,778 | 605,450 |
| Weights size (float32) | 14.7 MB | 3.6 MB | 2.7 MB | 2.4 MB |
| Computation per image (forward) | 7 MFLOPs | 80 MFLOPs | 125 MFLOPs | 108 MFLOPs |
| Training time per epoch (T4 GPU) | 0.7 s | 4.8 s | 11.7 s | 8.8 s |

Without augmentation the hybrid reaches almost the accuracy of the CNN (77.5% vs 78.9%) with 25% fewer parameters (20 points above the MLP), but it overfits more (98.3% training accuracy) and is about 2.4× slower per epoch. Removing the token mixing costs about 2 points and slows learning down (52.8% vs 65.8% test accuracy after epoch 1; 75% reached at epoch 9 instead of 3). With the Task 3 augmentation the hybrid gains more than the CNN (+4.5 vs +1.6 points at the last epoch) and matches it (82.0% vs 80.5% at the last epoch, 80.5% vs 81.2% over the last five epochs). The first token-mixing layer learns local, convolution-like mixing, the later ones mix distant positions (`results_task4/fig4_token_mixing.png`).

## Notes and limitations
- Each configuration was run with a single seed; differences of about 1 point are within noise.
- Test accuracy is reported at the final epoch, without selecting an epoch on the test set.
- No augmentation or learning-rate schedule is used in Tasks 1–2 (intentionally, so that overfitting is visible). Tasks 3–4 keep the constant learning rate and the 20 epochs of Task 1 so that the comparisons are fair.


