# Christian Ricci - 105669212 - Assignment 2 - Question 3
#
# The MNIST dataset is one of the most well-known datasets in the field of image processing. 
# It contains 60,000 images related to handwritten digits from 0 to 9 and is provided as a CSV file in the Q3 folder.
# In this file, each image is represented as a flattened vector. Classify this dataset using different methods and try to achieve at least 90% accuracy.

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Train and Test Data
train_df = pd.read_csv('Q3/mnist_train.csv')
test_df = pd.read_csv('Q3/mnist_test.csv')

# Split into features and labels
X_train = train_df.iloc[:, 1:].values / 255
y_train = train_df.iloc[:, 0].values
X_test = test_df.iloc[:, 1:].values / 255
y_test = test_df.iloc[:, 0].values

# K Neighbors Classifier Model
knc_model = KNeighborsClassifier()
knc_model.fit(X_train, y_train)

# K Neighbors Classifier Evaluation
preds = knc_model.predict(X_test)
print("")
print(f'K Neighbors Classifier Accuracy = {accuracy_score(y_test, preds)}')

# Logistic Regression Model
logistic_model = LogisticRegression(max_iter=500)
logistic_model.fit(X_train, y_train)

# Logistic Regression Evaluation
preds = logistic_model.predict(X_test)
print(f'Logistic Regression Accuracy = {accuracy_score(y_test, preds)}')