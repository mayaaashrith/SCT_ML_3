# Cats vs Dogs Image Classification using SVM

## Project Overview

This project classifies images of cats and dogs using Machine Learning. The Dogs vs Cats dataset from Kaggle was used to train and evaluate a Support Vector Machine (SVM) classifier.

## Dataset

* Total Images: 25,000
* Classes:

  * Cat
  * Dog

## Technologies Used

* Python
* OpenCV
* NumPy
* Scikit-Learn
* Scikit-Image (HOG)
* Matplotlib

## Workflow

1. Load images from dataset
2. Resize images to 64×64
3. Convert images to grayscale
4. Extract HOG features
5. Split dataset into training and testing sets
6. Standardize features
7. Train SVM classifier with RBF kernel
8. Evaluate performance

## Model Configuration

* Feature Extraction: HOG (Histogram of Oriented Gradients)
* Classifier: Support Vector Machine (SVM)
* Kernel: RBF
* C = 10
* Gamma = scale

## Results

* Accuracy: 79.32%
* Precision: ~80%
* Recall: ~79%
* F1-Score: ~79%

## Conclusion

Using HOG feature extraction significantly improved performance compared to raw pixel-based classification. The final SVM model achieved 79.32% accuracy on the test dataset.
