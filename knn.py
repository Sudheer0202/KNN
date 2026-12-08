
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create KNN Model
knn = KNeighborsClassifier(n_neighbors=5)

# Train Model
knn.fit(X_train, y_train)

# Make Predictions
y_pred = knn.predict(X_test)

# Model Accuracy
print("KNN Model Accuracy:")
print(accuracy_score(y_test, y_pred) * 100, "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict New Flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

new_flower = scaler.transform(new_flower)

prediction = knn.predict(new_flower)

print("\nPredicted Flower:")
print(iris.target_names[prediction[0]])

# Visualization
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred)

plt.title("KNN Classification")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.show()
