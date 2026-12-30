# Wildlife Hotspot Detector

Finds which parts of a photo contain wildlife. Each photo is resized to 800 x 600 and cut into an 8 x 8 grid, and every one of the 64 cells is labelled "animal" or "no animal" using hand-made image features instead of deep learning.

DS203 course project, IIT Bombay, by a team of four: Adarsh Rao, Preyash Shah, Vatsh Van and Vihaan Thaker.

> This is Preyash Shah's fork of the team repository, [VatshVan/Wildlife-Hotspot-Detector](https://github.com/VatshVan/Wildlife-Hotspot-Detector). Only this README differs.

![Two zebras with an 8 x 8 grid drawn over the photo](images_output/test_output_CIMG0076.JPG)

*The 8 x 8 grid on a course photo. This output is from an early version, which failed to mark any cells here.*

## Approach

1. **Prepare:** keep 431 of the 465 course photos, crop to 4:3 and resize.
2. **Describe each cell:** colour (HSV, LAB), texture (GLCM, LBP, CLBP), shape (HOG) and edges (Canny).
3. **Label with active learning:** start from a small labelled set, then repeatedly label the photos the model is least sure about. The team ended with 263 labelled photos.
4. **Classify:** compare logistic regression, k-nearest neighbours, SVM, random forest and XGBoost.

## Results

The [project slides](DS203_Grp10_Presentation%20(1)_compressed.pdf) report a **weighted F1 of 0.82** (precision 0.82, recall 0.81) on a held-out 20% of the 263 labelled photos. For the animal cells alone, F1 is **0.68**.

## What is in this repository

The code here is from earlier stages. **It does not include the training script for the final tree-based model, the full label set or the photos, so the 0.82 cannot be reproduced from it.**

| File | Purpose |
|---|---|
| `wildlife_labeler.py` | Click grid cells to label them |
| `train_model.py` | Train an SVM on HOG features from the labelled cells |
| `find_confusing.py` | List the 10 photos the SVM is least sure about, to label next |
| `Model_1.py` | Earlier attempt: anomaly detection without labels |
| `train_model_1.py` | Simpler version of that attempt |
| `models/` | Notebooks and copies from the unsupervised experiments (isolation forest, k-means) |
| `labels/` | 8 x 8 label grids for 42 photos |
| `images_output/` | Example outputs |

`model_training_report.txt` shows 99% accuracy, but that was measured on the same cells the SVM was trained on. It is not a test result.

## Run the labelling loop

Put your own photos in a folder called `images/`, then:

```bash
pip install opencv-python numpy scikit-image scikit-learn joblib
python wildlife_labeler.py    # label some photos
python train_model.py         # train on them
python find_confusing.py      # choose the next photos to label
```

Repeat the three steps. `find_confusing.py` saves its choices to `to_label.txt`, which the labeller opens next time.

## Licence

AGPL-3.0, as in the original repository. See [LICENSE](LICENSE).
