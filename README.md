# 🐱🐶 Cats vs Dogs Image Classification using SVM

## Overview

This project implements a Support Vector Machine (SVM) classifier to distinguish between images of cats and dogs using the Kaggle Dogs vs Cats dataset.

The images are preprocessed, converted into HOG (Histogram of Oriented Gradients) feature vectors, and classified using an SVM with an RBF kernel. The final model achieved **79.32% accuracy** on the test dataset.

---

## Dataset

Dataset: Kaggle Dogs vs Cats

* Total Images: 25,000
* Classes:

  * Cat
  * Dog

Download the dataset from Kaggle and place the extracted training images inside:

```text
data/
└── train/
    ├── cat.0.jpg
    ├── cat.1.jpg
    ├── ...
    ├── dog.0.jpg
    ├── dog.1.jpg
    └── ...
```

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Scikit-Learn
* Scikit-Image
* Matplotlib

---

## Project Workflow

1. Load images from the dataset
2. Resize images to 64 × 64 pixels
3. Convert images to grayscale
4. Extract HOG (Histogram of Oriented Gradients) features
5. Split the dataset into training and testing sets
6. Standardize feature values
7. Train an SVM classifier using an RBF kernel
8. Evaluate model performance using accuracy, confusion matrix, and classification report

---

## Model Configuration

### Feature Extraction

* HOG (Histogram of Oriented Gradients)
* Orientations: 9
* Pixels per Cell: 8 × 8
* Cells per Block: 2 × 2

### Classifier

* Algorithm: Support Vector Machine (SVM)
* Kernel: RBF
* C = 10
* Gamma = scale

---

## Results

### Accuracy

```text
79.32%
```

### Confusion Matrix

```text
[[2017  499]
 [ 535 1949]]
```

### Classification Report

| Metric    | Cat  | Dog  |
| --------- | ---- | ---- |
| Precision | 0.79 | 0.80 |
| Recall    | 0.80 | 0.78 |
| F1-Score  | 0.80 | 0.79 |

Overall Accuracy: **79.32%**

---

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd CatsDogs_SVM
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python svm_classifier.py
```

---

## Key Learning Outcomes

* Image preprocessing using OpenCV
* Feature extraction using HOG
* Binary image classification
* Support Vector Machines (SVM)
* Model evaluation using accuracy and classification metrics

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV
* Deep Learning using CNNs
* Real-time image prediction
* Model deployment using Flask or Streamlit

---

## Author

Aashrith Maya

B.Tech Computer Science & Machine Learning (CSM)
GITAM University, Hyderabad
