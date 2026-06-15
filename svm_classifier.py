import os
import cv2
import numpy as np

DATASET_PATH = "data/train"

data = []
labels = []


print("Loading images...")

from skimage.feature import hog


files = os.listdir(DATASET_PATH)

np.random.seed(42)
np.random.shuffle(files)

print("First 20 shuffled files:")
print(files[:20])

for filename in files:
    

    path = os.path.join(DATASET_PATH, filename)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    data.append(features)

    if filename.startswith("cat"):
        labels.append(0)
    elif filename.startswith("dog"):
        labels.append(1)
    else:
        continue

    

X = np.array(data)
y = np.array(labels)
print("Images loaded:", len(X))
print("Feature Shape:", X.shape)
print("Cats:", np.sum(y == 0))
print("Dogs:", np.sum(y == 1))

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)
from sklearn.preprocessing import StandardScaler

print("Scaling features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaling complete")


print("Training SVM...")

from sklearn.svm import SVC

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

model.fit(X_train, y_train)

print("Training Complete!")
print("Making predictions...")

predictions = model.predict(X_test)

print("Predictions complete!")
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Accuracy: {accuracy*100:.2f}%")
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))
