# Christian Ricci - 105669212 - Assignment 2 - Question 2
#
# For the Cat and Dog dataset provided in the Q2 folder, perform classification using all the methods you know and try to achieve the best possible result.
# Compare the algorithms carefully and tune the parameters so that the best result can be obtained.
# Save the trained model and test it on several images from the internet. Was the model able to correctly predict the images?

import glob
import cv2
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Train Data
train_features = []
train_labels = []

for i, address in enumerate(glob.glob("Q2/train\\*\\*")):
    img = cv2.imread(address)
    img = cv2.resize(img, (32,32))
    img = img/255
    img = img.flatten()
    
    train_features.append(img)
    train_labels.append(address.split('\\')[-1].split(".")[0])

    if i%200 == 0:
        print(f'[INFO] {i} images processed!')

# Test Data
test_features = []
test_labels = []

for i, address in enumerate(glob.glob("Q2/test\\*\\*")):
    img = cv2.imread(address)
    img = cv2.resize(img, (32,32))
    img = img/255
    img = img.flatten()
    
    test_features.append(img)
    test_labels.append(address.split('\\')[-1].split(".")[0])

    if i%5 == 0:
        print(f'[INFO] {i} images processed!')

X_train = np.array(train_features)
y_train = np.array(train_labels)
X_test = np.array(test_features)
y_test = np.array(test_labels)

# K Neighbors Classifier Model
knc_model = KNeighborsClassifier()
knc_model.fit(X_train, y_train)
joblib.dump(knc_model, "cat_dog_detector_knc.z")

# K Neighbors Classifier Evaluation
preds = knc_model.predict(X_test)
print("")
print("K Neighbors Classifier Accuracy = ", accuracy_score(y_test, preds))

# Logistic Regression Model
logistic_model = LogisticRegression(max_iter=500)
logistic_model.fit(X_train, y_train)
joblib.dump(logistic_model, "cat_dog_detector_lr.z")

# Logistic Regression Evaluation
preds = logistic_model.predict(X_test)
print("Logistic Regression Accuracy = ", accuracy_score(y_test, preds))