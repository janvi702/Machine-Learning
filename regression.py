import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Generate synthetic data with a linear trend plus noise
rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(200, 1))
y = 3.5 * X[:, 0] + 2.0 + rng.normal(0, 2.0, size=200)

# 2. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Fit the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict and evaluate on test data
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Intercept: {model.intercept_:.2f}")
print(f"Slope: {model.coef_[0]:.2f}")
print(f"Test MSE: {mse:.2f}")
print(f"Test R²: {r2:.3f}")

# 5. Visualize test data and fitted regression line
x_line = np.linspace(0, 10, 100).reshape(-1, 1)
y_line = model.predict(x_line)

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, alpha=0.75, label="Test data")
plt.plot(x_line, y_line, color="red", linewidth=2, label="Fitted line")
plt.title("Linear Regression Fit")
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.tight_layout()
plt.show()
