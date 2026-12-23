# Brain tumour MRI classification

Dataset: Kaggle "Brain Tumor MRI Dataset" (masoudnickparvar/brain-tumor-mri-dataset), 4 classes.
Download and unzip so that `data/Training/<class>/` and `data/Testing/<class>/` exist.

## Run
    pip install -r requirements.txt
    python download_and_train.py   # or: python train.py --data data
    streamlit run app.py

## Results (5521 train, 1205 test after removing exact duplicates)
A trained model is included in `outputs/`, so just run `streamlit run app.py` and upload an image
(try `sample_images/`). Use Python 3.12 and the pinned requirements, preferably in a fresh virtual
environment with no other OpenCV package installed.

Features + SVM: CV macro F1 0.963, test accuracy 97.8%. See `outputs/model_comparison.csv`.
Data came from the public GitHub copy tripathy-ji/brain-tumor-mri-classification-pytorch-gradio
(matching a second copy, Noor-Alshaib/tumor_classification), not directly from Kaggle.
HOG was added after seeing test scores for the earlier features; it was chosen using CV only.

## Module interfaces
| Stage | Function | Input -> output |
|---|---|---|
| Acquisition | load_image | file bytes -> RGB array, info |
| Enhancement | preprocess | RGB -> dict of 256x256 images |
| Frequency | fft_filter, wavelet_compress | gray -> spectrum/low/high; image/ratio |
| Segmentation | segment | gray -> dict of masks and edges |
| Features | extract_features | RGB -> dict (shape, GLCM, colour, histogram, grid) |
| Analytics | train.py | folders -> model.joblib, metrics |
| Interface | app.py | upload -> views, prediction, CSV export |

## Evaluation design
Raw-pixel logistic regression is the baseline. Features include HOG. Feature models use SelectKBest inside the
pipeline (no selection leakage). The model is chosen by 5-fold CV on Training, then reported
on Testing. Exact duplicate files are removed. Metrics: accuracy, macro F1, one-vs-rest AUC,
confusion matrix, PSNR, SSIM, time per image, model size.

## Limitations
- No patient IDs are used, so slices from one patient may appear in different folds or splits; scores may be optimistic.
- Only byte-identical duplicates are removed, not near-duplicates.
- MRI is grayscale, so hue and saturation carry little or no tumour information.
- Otsu and K-means find bright tissue, not verified tumour. No ground-truth masks, so no Dice/IoU.
- Image source, size or contrast may correlate with class. No external or clinical validation.
- PSNR/SSIM against the original measure change, not diagnostic improvement.

## Possible extension
Compare against a pre-trained CNN (for example MobileNetV2) using the same split.
