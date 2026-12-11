from sklearn.linear_model import LinearRegression
import numpy as np

# Training data: [Square footage] -> Price (in thousands)
X = np.array([[1000], [1500], [2000], [2500]])
y = np.array([200, 300, 400, 500])

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Predict the price of a 1,800 sq ft house
prediction = model.predict([[1800]])
print(f"Predicted price: ${prediction[0]:.2f}k")
