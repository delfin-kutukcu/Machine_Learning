# Skin Lesion Classification on PAD-UFES-20

Term project for **YAP 470 / BİL 570 Machine Learning** (TOBB ETÜ, Fall 2026).
Eight classifiers are compared for six-class skin lesion diagnosis from smartphone photographs, all on the **same patient-grouped 5-fold cross-validation** and one held-out patient-disjoint test set, with **macro-F1** as the main metric.

- 📄 Final report (IEEE format): [`report/231101016_son_rapor.pdf`](report/231101016_son_rapor.pdf)
- 💻 Notebook that produces every number, table and figure in the report: [`notebooks/231101016_son_rapor.ipynb`](notebooks/231101016_son_rapor.ipynb)
- 🎥 5-minute video presentation: [youtu.be/Wn0JY8MOF4Y](https://youtu.be/Wn0JY8MOF4Y)

## Dataset
[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2) (CC BY 4.0): 2298 smartphone images, 1373 patients, 6 classes: BCC 845, ACK 730, NEV 244, SEK 235, SCC 192, MEL 52.
Only the image is used as model input; metadata is used only for labels and patient IDs. The data is **not** included in this repository.

## Methods
- **Frozen ImageNet ResNet50 embeddings (2048-d)** + kNN, decision tree, random forest, gradient boosting, logistic regression, linear SVM, MLP
- **Fine-tuned ResNet50**: three variants (full / layer4 + head only / strong augmentation) × three seeds; the variant was chosen by a rule fixed before running
- Patient-grouped `StratifiedGroupKFold`, seed 470; MLP/CNN early stopping uses an inner patient-grouped validation split, never the evaluation fold

## Results

| Method | Input | CV macro-F1 | Test macro-F1 |
|---|---|---|---|
| kNN | L2 + PCA64 | 0.366 ± 0.031 | 0.372 |
| Decision tree | raw 2048 | 0.283 ± 0.039 | 0.255 |
| Random forest | raw 2048 | 0.444 ± 0.042 | 0.438 |
| Gradient boosting | PCA64 | 0.413 ± 0.042 | 0.396 |
| Linear SVM | raw 2048 | 0.505 ± 0.031 | 0.482 |
| Logistic regression | L2 2048 | 0.505 ± 0.024 | 0.484 |
| MLP (5 seeds) | raw 2048 | 0.500 ± 0.046 | 0.540 ± 0.012 |
| **ResNet50 fine-tuned** (3 seeds) | image 224 | **0.524 ± 0.022** | **0.586 ± 0.013** |

The fine-tuned network is best on average, but on the same folds it beats the linear models in only 3 of 5 folds, and its seed-to-seed variation (≈0.03) is as large as the gain. Its test advantage comes mainly from higher SCC and MEL recall. See the report for paired comparisons, error analysis and limitations.

![CV results](visuals/fig_cv.png)
![Confusion matrices](visuals/fig_cm.png)

## Reproducing
1. Download PAD-UFES-20 and place it in Google Drive under `Colab Notebooks/pad_ufes/`:
   `metadata.csv`, `images/imgs_part_1.zip`, `imgs_part_2.zip`, `imgs_part_3.zip`, and `emb_resnet50.npy`
   (2048-d global-average-pooled ImageNet ResNet50 features, 224×224 input, ImageNet normalisation, one row per `metadata.csv` row).
2. Open the notebook in Colab with a **T4 GPU** runtime and run *Restart session and run all* (~35 min).
   Set `FORCE_RERUN = True` in the CNN cell to retrain instead of reading cached results.
3. All outputs (`report_numbers.json`, LaTeX tables, figures) are written to `pad_ufes/son_rapor_cache/`. The versions used in the report are in [`results/`](results) and [`visuals/`](visuals).

Environment of the reported run: Tesla T4, PyTorch 2.14, scikit-learn 1.6.1, NumPy 2.4, Python 3.13. A rerun reproduced every number exactly. The PCA-64 tree-ensemble rows can shift by up to ~0.02 per fold across machines (randomized SVD + BLAS threading); this is discussed in the report.

## AI use
Claude (Anthropic) was used as an assistant for code drafting and report writing; all code was run and every number checked by the author (details in the report's "Use of AI Tools" section).
