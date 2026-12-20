# Computer Vision for Restoration and Recognition of Weathered Ancient Inscriptions

### A hybrid classical and machine-learning approach for inscription enhancement and stroke segmentation

---

## Overview

Weathering, fading, uneven illumination and surface degradation make ancient inscriptions hard to read, both for manual examination and for automated character analysis. This project builds a computer vision framework that:

- enhances the visibility of weathered inscription marks,
- compares classical image-processing pipelines for stroke segmentation,
- trains and evaluates machine-learning models for pixel-level stroke segmentation, and
- explores candidate extraction and glyph grouping towards character recognition.

A Multi-Layer Perceptron (MLP) is trained on synthetically degraded inscription-like images and compared against classical segmentation pipelines. The real-image experiments use the Bhabru (Bairat) inscription.

## Pipeline

### Classical pipeline

```
Input image
  → Pre-processing        (grayscale & polarity correction, illumination correction)
  → Enhancement           (denoising, CLAHE, sharpening)
  → Classical segmentation (Sato ridge map, Sauvola threshold)
  → Post-processing       (cleanup, candidate grouping)
  → Output                (enhanced image + binary strokes)
```

### ML pipeline

```
Enhanced image
  → ML pixel features     (per-pixel features for stroke vs background)
  → ML pixel segmentation (4 models compared; MLP selected → stroke probability map)
  → Learned blob filtering (Random Forest vs hand-written blob rule)
  → Glyph grouping        (HOG + PCA + K-means, exploratory)
  → Evaluation            (held-out F1: classical vs ML)
```

## Techniques Used

| Stage | Techniques |
|---|---|
| Pre-processing | Grayscale conversion, flat-field illumination correction |
| Denoising | Median filtering, bilateral filtering, non-local means |
| Enhancement | CLAHE, unsharp masking |
| Segmentation | Sato ridge filtering, Sauvola thresholding |
| Post-processing | Connected components, morphological cleanup |
| Feature extraction / grouping | HOG, PCA, K-means |

## Dataset

| | Details |
|---|---|
| **Real image** | Bhabru (Bairat) inscription, from Wikimedia Commons |
| **Synthetic** | Controlled fading, blur, noise, illumination variation and simulated pits |
| **Split** | 24 training · 6 validation · 9 held-out test synthetic images across three degradation levels (mild, medium, severe) |

The synthetic text is computer-generated English lettering, not verified Brahmi annotations.

## Results

All scores are F1 on the **held-out synthetic test set**.

### Stroke segmentation: best classical pipeline vs MLP

| Degradation | Best classical | MLP |
|---|---|---|
| Mild | 0.811 | **0.965** |
| Medium | 0.660 | **0.878** |
| Severe | 0.454 | **0.653** |

### Blob filtering: hand-written rule vs Random Forest

| Degradation | Hand rule | Random Forest |
|---|---|---|
| Mild | 0.806 | **0.916** |
| Medium | 0.742 | **0.779** |
| Severe | 0.570 | **0.613** |

### Pixel models (validation)

| Model | F1 | ROC-AUC |
|---|---|---|
| **MLP (selected)** | **0.838** | **0.959** |
| Gradient Boosting | 0.821 | 0.953 |
| Random Forest | 0.813 | 0.948 |
| Logistic Regression | 0.725 | 0.918 |

> These are synthetic benchmark results and not real Brahmi recognition accuracy. Glyph grouping (HOG + PCA + K-means) is exploratory and not scored.

## Repository Structure

> Update this to match your actual files.

```
.
├── README.md
├── inscription_restoration.ipynb   # Full pipeline: enhancement, segmentation, ML, evaluation
├── data/
│   ├── real/                       # Bhabru inscription image
│   └── synthetic/                  # Generated degraded images (train / val / test)
├── outputs/                        # Enhanced images, probability maps, blob detections
├── requirements.txt
└── LICENSE
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn jupyter
```

### 3. Run

```bash
jupyter notebook inscription_restoration.ipynb
```

The notebook was developed in **Google Colab**, so you can also upload it there and run it directly.

## Tools & Technologies

Python · OpenCV · NumPy · Pandas · Matplotlib · scikit-image · scikit-learn · Google Colab

## Future Work

- Build a dataset with verified Brahmi annotations
- Develop script-specific recognition models
- Evaluate on more real inscription images
- Move glyph grouping from exploratory to scored evaluation


## References

1. S. Wang, W. Guo, Y. Xu, D. Liu and X. Li, "Coarse-to-Fine Generative Model for Oracle Bone Inscriptions Inpainting," *Proc. Workshop on Machine Learning for Ancient Languages (ML4AL)*.
2. S. Gordin, M. Alper, A. Romach, L. D. S. Santos, N. Yochai and R. Lalazar, "CuReD: Deep Learning Optical Character Recognition for Cuneiform Text Editions and Legacy Materials," *Proc. ML4AL*, 2024.
3. Wikimedia Commons, Bhabru inscription image.
4. OpenCV, scikit-learn and scikit-image documentation.

