
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()

X = iris.data
Y = iris.target

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

# Create ML model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Test the model
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("===== IRIS FLOWER PREDICTION =====")

print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
                            target_names=iris.target_names))

# Get user input
print("\nEnter flower measurements:")

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width: "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width: "))

# Predict flower
new_flower = np.array([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]])

prediction = model.predict(new_flower)

# Display result
flower_name = iris.target_names[prediction[0]]

print("\nPredicted Flower:", flower_name)
