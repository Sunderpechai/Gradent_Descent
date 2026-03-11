import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load Dataset
data = pd.read_csv("House Price Prediction Dataset.csv")
print("First 5 rows of data:")
print(data.head())

# 2. Encode categorical columns
le = LabelEncoder()
for col in ["Location", "Condition", "Garage"]:
    data[col] = le.fit_transform(data[col])

print("\nAfter Encoding:")
print(data.head())

# 3. Features and Target
X = data.drop("Price", axis=1)
y = data["Price"].values

# 4. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Gradient Descent (Multivariate)
w = np.zeros(X_scaled.shape[1])
b = 0
lr = 0.01
epochs = 1000
n = len(X_scaled)

loss_history = []

for i in range(epochs):
    y_pred = np.dot(X_scaled, w) + b
    
    dw = (-2/n) * np.dot(X_scaled.T, (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)
    
    w = w - lr * dw
    b = b - lr * db
    
    mse = np.mean((y - y_pred)**2)
    loss_history.append(mse)
    
    if i % 100 == 0:
        print("Epoch:", i, "MSE:", mse)

print("\nTrained Model:")
print("Weights:", w)
print("Bias:", b)

# 6. Final Predictions
y_pred_final = np.dot(X_scaled, w) + b

# ------------------ CLEAN LINE CHARTS ------------------

# Plot 1: Loss Curve (Log scale for clean linear look)
plt.plot(loss_history)
plt.yscale("log")
plt.xlabel("Epochs")
plt.ylabel("Log(MSE)")
plt.title("Training Loss Curve - Gradient Descent")
plt.show()

# Plot 2: Actual vs Predicted (Line)
plt.plot(y[:100], label="Actual Price")
plt.plot(y_pred_final[:100], label="Predicted Price")
plt.xlabel("Sample Index")
plt.ylabel("House Price")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.show()
