# CNN vs MLP and Overfitting on CIFAR-10

Homework 3 – Machine Learning & Neural Networks for Neuroscience, Bar-Ilan University.
Authors: Mahima Chaudhary, Mariya Zastenskaya

This repository studies how network architecture affects learning, performance, interpretability and generalization on CIFAR-10 (50,000 training / 10,000 test images, 32×32×3, 10 classes). All models are implemented in PyTorch.

## Repository structure

| Path | Description |
|---|---|
| `common.py` | Shared code: data loading and normalization, `MLP` and `CNN` model classes, training and evaluation loops |
| `task1_cnn_vs_mlp.py` | **Task 1.** Hyperparameter search, 5-fold cross-validation, test evaluation, efficiency comparison, weight visualization |
| `task2_overfitting.py` | **Task 2.** Small vs large CNN, overfitting-onset detection, dropout vs weight decay |
| `task3_augmentation.py` | **Task 3.** Data augmentation *(to be added)* |
| `task4_creativity.py` | **Task 4.** Creativity task *(to be added)* |
| `results_task1/` | Figures, `summary.json`, `hyperparam_search.csv`, `histories.json`, trained weights |
| `results_task2/` | Figures, `summary.json`, `histories.json` |
| `report/` | Final PDF report |
| `requirements.txt` | Python dependencies |

## Setup and running

```bash
pip install -r requirements.txt
python task1_cnn_vs_mlp.py --quick    # tiny debug run (about 1 minute)
python task1_cnn_vs_mlp.py            # full run
python task2_overfitting.py --quick
python task2_overfitting.py           # full run
```
CIFAR-10 is downloaded automatically into `./data/` on the first run. The results in this repository were produced on a Google Colab T4 GPU; a GPU is strongly recommended. Seeds are fixed (`set_seed(0)`), but GPU nondeterminism can cause small run-to-run differences.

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

## Notes and limitations
- Each configuration was run with a single seed; differences of about 1 point are within noise.
- Test accuracy is reported at the final epoch, without selecting an epoch on the test set.
- No augmentation or learning-rate schedule is used in Tasks 1–2 (intentionally, so that overfitting is visible).

## Report
The full report is in `report/`.
