import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("churn_data.csv")

# Features
X = data[["Age", "MonthlyCharges", "Tenure"]]

# Target
y = data["Churn"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression()

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n=== Customer Churn Prediction System ===")
print(f"Model Accuracy: {accuracy*100:.2f}%")

print("\nEnter Customer Details")

age = int(input("Age: "))
charges = float(input("Monthly Charges: "))
tenure = int(input("Tenure (Months): "))

result = model.predict([[age, charges, tenure]])

if result[0] == 1:
    print("\nPrediction: Customer is likely to churn.")
else:
    print("\nPrediction: Customer is likely to stay.")