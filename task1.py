# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# Load Dataset
X, y = make_moons(n_samples=500, noise=0.2, random_state=0)
y = y.reshape(-1, 1)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Define Activation Functions
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def tanh(z):
    return np.tanh(z)

def relu(z):
    return np.maximum(0, z)

# Define Derivatives
def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)

def d_tanh(z):
    return 1 - np.tanh(z) ** 2

def d_relu(z):
    return (z > 0) * 1.0

# Store Activation Functions
activations = {
    "sigmoid": (sigmoid, d_sigmoid),
    "tanh": (tanh, d_tanh),
    "relu": (relu, d_relu)
}

# Initialize Parameters
def initialize_parameters(n_x, n_h, n_y, seed=1):
    np.random.seed(seed)
    W1 = np.random.randn(n_x, n_h) * 0.1
    b1 = np.zeros((1, n_h))
    W2 = np.random.randn(n_h, n_y) * 0.1
    b2 = np.zeros((1, n_y))

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

# Forward Propagation
def forward_propagation(X, params, activation):
    act, _ = activations[activation]

    Z1 = np.dot(X, params["W1"]) + params["b1"]
    A1 = act(Z1)

    Z2 = np.dot(A1, params["W2"]) + params["b2"]
    A2 = sigmoid(Z2)

    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache

# Compute Loss
def compute_loss(A2, y):
    eps = 1e-8
    m = y.shape[0]

    loss = -np.sum(
        y * np.log(A2 + eps) +
        (1 - y) * np.log(1 - A2 + eps)
    ) / m

    return loss

# Backward Propagation
def backward_propagation(X, y, params, cache, activation):
    _, d_act = activations[activation]
    m = X.shape[0]

    dZ2 = cache["A2"] - y
    dW2 = np.dot(cache["A1"].T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = np.dot(dZ2, params["W2"].T)
    dZ1 = dA1 * d_act(cache["Z1"])

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

# Update Parameters Using Gradient Descent
def update_parameters(params, grads, lr):
    params["W1"] -= lr * grads["dW1"]
    params["b1"] -= lr * grads["db1"]
    params["W2"] -= lr * grads["dW2"]
    params["b2"] -= lr * grads["db2"]

    return params

# Train Neural Network
def train(X, y, n_h, activation, lr=0.5, epochs=3000):
    params = initialize_parameters(X.shape[1], n_h, 1)
    losses = []

    for i in range(epochs):
        A2, cache = forward_propagation(X, params, activation)
        loss = compute_loss(A2, y)
        grads = backward_propagation(X, y, params, cache, activation)
        params = update_parameters(params, grads, lr)

        losses.append(loss)

    return params, losses

# Make Predictions
def predict(X, params, activation):
    A2, _ = forward_propagation(X, params, activation)
    return (A2 > 0.5).astype(int)

# Calculate Accuracy
def accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true) * 100

# Train Using Tanh Activation
params, losses = train(X_train, y_train, n_h=8, activation="tanh")

# Display Results
print("Final loss:", round(losses[-1], 4))
print("Train accuracy:", round(accuracy(predict(X_train, params, "tanh"), y_train), 1), "%")
print("Test accuracy:", round(accuracy(predict(X_test, params, "tanh"), y_test), 1), "%")

# Compare Sigmoid, Tanh and ReLU
results = {}

for name in ["sigmoid", "tanh", "relu"]:
    params, losses = train(X_train, y_train, n_h=8, activation=name)

    train_acc = accuracy(predict(X_train, params, name), y_train)
    test_acc = accuracy(predict(X_test, params, name), y_test)

    results[name] = {
        "params": params,
        "losses": losses,
        "train": train_acc,
        "test": test_acc
    }

    plt.plot(losses, label=name)

# Plot Loss Curves
plt.title("Loss Curves")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Display Activation Comparison
print("Activation   Train Accuracy   Test Accuracy")

for name, r in results.items():
    print(f"{name:<12} {r['train']:>8.1f}%  {r['test']:>8.1f}%")

# Plot Decision Boundary
def plot_boundary(X, y, params, activation):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = predict(grid, params, activation).reshape(xx.shape)

    plt.contourf(xx, yy, Z, cmap="coolwarm", alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="coolwarm", edgecolor="k")
    plt.title("Decision Boundary (" + activation + ")")
    plt.show()

# Display Decision Boundary
plot_boundary(X_test, y_test, results["tanh"]["params"], "tanh")