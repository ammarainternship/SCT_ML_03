from sklearn import svm
from sklearn.metrics import accuracy_score
import numpy as np

# Sample image features (replace with Kaggle Dogs vs Cats dataset features)
X_train = np.array([
    [10,20,30],[12,22,28],[200,180,170],[210,175,165]
])
y_train = np.array([0,0,1,1])  # 0=Cat, 1=Dog

X_test = np.array([
    [11,21,29],
    [205,178,168]
])
y_test = np.array([0,1])

model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Accuracy:", accuracy_score(y_test, predictions))
