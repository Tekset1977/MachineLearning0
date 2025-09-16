import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("D3.csv")
X1 = data.iloc[:, 0].values
X2 = data.iloc[:, 1].values
X3 = data.iloc[:, 2].values
Y = data.iloc[:, 3].values

# Gradient Descent Function
def gradient_descent(X, Y, alpha=0.05, iterations=1000):
    m = len(Y)
    theta0, theta1 = 0, 0
    cost_history = []

    for _ in range(iterations):
        Y_pred = theta0 + theta1 * X
        error = Y_pred - Y

        # Compute gradients
        d_theta0 = (1/m) * np.sum(error)
        d_theta1 = (1/m) * np.sum(error * X)

        # Update parameters
        theta0 -= alpha * d_theta0
        theta1 -= alpha * d_theta1

        # Compute cost
        cost = (1/(2*m)) * np.sum(error**2)
        cost_history.append(cost)

    return theta0, theta1, cost_history

# Run regression for each explanatory variable
learning_rate = 0.05
iterations = 1000
variables = {'X1': X1, 'X2': X2, 'X3': X3}
results = {}

for var, X in variables.items():
    theta0, theta1, cost_history = gradient_descent(X, Y, learning_rate, iterations)
    results[var] = (theta0, theta1, cost_history)

    # Plot regression line
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.scatter(X, Y, color='blue')
    plt.plot(X, theta0 + theta1*X, color='red')
    plt.title(f"Regression Line for {var}")
    plt.xlabel(var)
    plt.ylabel("Y")

    # Plot cost over iterations
    plt.subplot(1,2,2)
    plt.plot(range(iterations), cost_history, color='green')
    plt.title(f"Cost over Iterations for {var}")
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.show()

# Find best explanatory variable
final_costs = {var: cost[-1] for var, (_, _, cost) in results.items()}
best_var = min(final_costs, key=final_costs.get)

print("Final Models:")
for var, (theta0, theta1, cost) in results.items():
    print(f"{var}: Y = {theta0:.4f} + {theta1:.4f}*{var}, Final Cost = {cost[-1]:.4f}")

print(f"\nBest explanatory variable: {best_var}")
