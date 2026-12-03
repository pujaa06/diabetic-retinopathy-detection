# Diabetic Retinopathy Detection from Retinal Images

Deep learning case study that grades diabetic retinopathy (DR) severity from retinal fundus photos, with a focus on **referable DR** (Moderate or worse), the point where a patient should be sent to an ophthalmologist.

I compared three setups (ResNet50 with classification, ResNet50 with regression, EfficientNet-B0 with regression), picked the best one using the validation set only, and then checked what it actually looks at using Grad-CAM.

**Best model: ResNet50 + Regression → Test QWK 0.892, referable-DR sensitivity 92.8%, AUC 0.980**

---

## Dataset

- **APTOS 2019** (224x224, Gaussian filtered version) from Kaggle: [`sovitrath/diabetic-retinopathy-224x224-gaussian-filtered`](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered)
- 3,662 images, 5 grades: No DR, Mild, Moderate, Severe, Proliferative
- Heavily imbalanced: about half the images are No DR, only 193 are Severe

| Grade | Class | Images |
|---|---|---|
| 0 | No DR | 1805 |
| 1 | Mild | 370 |
| 2 | Moderate | 999 |
| 3 | Severe | 193 |
| 4 | Proliferative | 295 |

**Split:** stratified 70 / 15 / 15 → 2563 train, 549 validation, 550 test.

## Approach

| | |
|---|---|
| Backbones | ResNet50, EfficientNet-B0 (ImageNet pretrained) |
| Experiment 1 | ResNet50 + 5-class output, CrossEntropy loss |
| Experiment 2 | ResNet50 + single severity score, SmoothL1 loss (regression) |
| Experiment 3 | EfficientNet-B0 + regression |
| Augmentation | flips, rotation (30°), color jitter |
| Class imbalance | `WeightedRandomSampler` to oversample rare grades |
| Optimizer | AdamW (lr 3e-4, weight decay 1e-4), cosine LR schedule |
| Training | 8 epochs, batch size 32, mixed precision (AMP) on a T4 GPU |
| Model selection | best epoch picked on **validation QWK** |
| Regression cutoffs | grade thresholds tuned on **validation** to maximise QWK, then applied to test |

The test set is used **once**, at the very end, so the numbers below are not tuned on test data.

**Metrics:** Quadratic Weighted Kappa (QWK, the standard metric for DR grading since it penalises far-off mistakes more), accuracy, and for the referable-DR task (grade >= 2): sensitivity, specificity and AUC.

## Results

### Model comparison (test set)

| Model | Val QWK | Test QWK | Test Acc | Sensitivity (ref) | Specificity (ref) | AUC (ref) | Train time |
|---|---|---|---|---|---|---|---|
| ResNet50 + CrossEntropy | 0.871 | 0.876 | **0.798** | 0.870 | **0.979** | **0.983** | 2.5 min |
| **ResNet50 + Regression** | **0.901** | **0.892** | 0.749 | **0.928** | 0.933 | 0.980 | 2.4 min |
| EfficientNet-B0 + Regression | 0.896 | 0.873 | 0.725 | 0.857 | 0.942 | 0.973 | 2.2 min |

ResNet50 + Regression was chosen as the best model because it had the highest **validation** QWK. It also has the best sensitivity, which matters most here since missing a sick patient is worse than a false alarm.

### Best model: per-class report (test set)

Tuned cutoffs between grades: `[0.45, 1.40, 2.50, 3.30]`

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No DR | 0.98 | 0.96 | 0.97 | 271 |
| Mild | 0.58 | 0.57 | 0.58 | 56 |
| Moderate | 0.72 | 0.57 | 0.64 | 150 |
| Severe | 0.21 | 0.62 | 0.31 | 29 |
| Proliferative | 0.65 | 0.34 | 0.45 | 44 |
| **Accuracy** | | | **0.75** | 550 |

### Error analysis

- 138 / 550 predictions were wrong, but **87.7% of those errors were only one grade off**.
- **16 of 223** referable cases (grade >= 2) were predicted as non-referable, so about 7% missed.
- No DR is easy to detect (F1 0.97). The hard part is the middle: the biggest confusion is **Moderate predicted as Severe (47 cases)**, which is why Severe precision is so low (0.21).
- Proliferative recall is only 0.34, with 20 of 44 cases predicted as Severe. Rare grades plus subtle differences between neighbouring grades make this the weakest area.

### Explainability (Grad-CAM)

Grad-CAM heatmaps show where the model looked. For a trustworthy model, the red regions should sit on lesions (haemorrhages, exudates, vessels) and not on the image border. I plotted heatmaps for both correct predictions and failure cases, see Section 5 of the notebook.

### Single-image inference

`predict_image(path)` returns the predicted grade, flags the image as **REFER** if grade >= 2, and shows the Grad-CAM overlay (Section 6 of the notebook).

All plots (class distribution, training curves, confusion matrix, ROC curves, Grad-CAM) are saved in the notebook outputs, so you can view them by opening `DL_case_study.ipynb` in this repo.

## How to run

1. Open `DL_case_study.ipynb` in Google Colab.
2. Set the runtime to **GPU (T4)**: Runtime → Change runtime type.
3. Run all cells. The dataset downloads automatically through `kagglehub`.

All three experiments take roughly 10-15 minutes on a T4. The best model is saved as `best_dr_model.pt`.

```bash
# if running locally instead
pip install kagglehub torch torchvision opencv-python scikit-learn pandas matplotlib
```

## Tech stack

Python, PyTorch, torchvision, scikit-learn, OpenCV, pandas, NumPy, Matplotlib, kagglehub

## Limitations and future work

- Single run with a single random seed (42), so there are no confidence intervals. Small differences between models (e.g. 0.892 vs 0.876 QWK) may not be significant.
- Only 8 epochs and 224x224 images. Higher resolution would likely help spot small lesions like microaneurysms.
- Trained and tested on one dataset (APTOS). No external validation, so performance on other cameras and populations is unknown.
- Severe and Proliferative grades are under-represented and still poorly handled.
- Ideas to try: larger input size, ordinal regression losses, test-time augmentation, ensembling, k-fold cross-validation, and more rigorous calibration.

## Disclaimer

This is an educational project. It is **not a medical device** and must not be used for real clinical diagnosis or screening decisions.

## Acknowledgements

- APTOS 2019 Blindness Detection dataset (Asia Pacific Tele-Ophthalmology Society)
- Preprocessed 224x224 version by [sovitrath](https://www.kaggle.com/sovitrath) on Kaggle
- Pretrained weights from torchvision
