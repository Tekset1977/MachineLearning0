import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("D3.csv")
X = data.iloc[:, 0:3].values  # X1, X2, X3
Y = data.iloc[:, 3].values
m = len(Y)

# Add a column of ones for intercept (theta0)
X_b = np.c_[np.ones((m, 1)), X]  # shape (m, 4): [1, X1, X2, X3]

# Gradient Descent for multiple variables
def gradient_descent_multi(X, Y, alpha=0.05, iterations=1000):
    m, n = X.shape
    theta = np.zeros(n)  # theta0, theta1, theta2, theta3
    cost_history = []

    for _ in range(iterations):
        Y_pred = X @ theta
        error = Y_pred - Y

        # Gradient computation
        gradients = (1/m) * (X.T @ error)
        theta -= alpha * gradients

        # Cost function
        cost = (1/(2*m)) * np.sum(error**2)
        cost_history.append(cost)

    return theta, cost_history

# Try different learning rates
learning_rates = [0.1, 0.05, 0.01]
iterations = 1000
best_theta = None
best_cost = float('inf')
best_alpha = None

for alpha in learning_rates:
    theta, cost_history = gradient_descent_multi(X_b, Y, alpha, iterations)
    
    # Plot cost over iterations
    plt.plot(range(iterations), cost_history, label=f"alpha={alpha}")
    
    # Track best model
    if cost_history[-1] < best_cost:
        best_cost = cost_history[-1]
        best_theta = theta
        best_alpha = alpha

plt.title("Cost over Iterations for Different Learning Rates")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.legend()
plt.show()

# Report final best model
print(f"Best learning rate: {best_alpha}")
print(f"Final model: Y = {best_theta[0]:.4f} + {best_theta[1]:.4f}*X1 + {best_theta[2]:.4f}*X2 + {best_theta[3]:.4f}*X3")
print(f"Final cost: {best_cost:.4f}")

# Predictions for given points
new_points = np.array([[1, 1, 1], [2, 0, 4], [3, 2, 1]])
new_points_b = np.c_[np.ones((new_points.shape[0], 1)), new_points]  # Add intercept column
predictions = new_points_b @ best_theta
print("\nPredictions:")
for point, pred in zip(new_points, predictions):
    print(f"X1={point[0]}, X2={point[1]}, X3={point[2]} --> Y={pred:.4f}")
