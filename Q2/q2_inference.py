# Christian Ricci - 105669212 - Assignment 2 - Question 2

import glob
import cv2
import joblib
import numpy as np

# Loading Models
knc_model = joblib.load("cat_dog_detector_knc.z")
lr_model = joblib.load("cat_dog_detector_lr.z")

# Preprocessing Function
def preprocessing(address):
    image = cv2.imread(address)
    image = cv2.resize(image, (32, 32))
    image = image / 255
    image = image.flatten()
    return np.array([image])

# K Neighbors Classifier Prediction Function
def knc_prediction(img):
    pred = knc_model.predict(img)[0]
    if pred =='cat':
        pred = 'cat'
    else:
        pred = 'dog'
    return pred

# Logistic Regression Prediction Function
def lr_prediction(img):
    pred = lr_model.predict(img)[0]
    if pred =='cat':
        pred = 'cat'
    else:
        pred = 'dog'
    return pred

# Visualization Function
def visualization(pred, address, model):
    image = cv2.imread(address)
    cv2.putText(image, pred, (40, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0),2)

    if (model == 'KNC'):
        cv2.imshow('K Neighbors Classifier', image)
    else:
        cv2.imshow('Logistic Regression', image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Testing Internet Images
for image in glob.glob("Q2/internet_test/*"):
    
    img = preprocessing(image)
    label_knc = knc_prediction(img)
    label_lr = lr_prediction(img)
    visualization(label_knc, image, "KNC")
    visualization(label_lr, image, "LR")

    print("")
    print("Image:", image)
    print("KNC Prediction:", label_knc, ", LR Prediction:", label_lr)

print("")