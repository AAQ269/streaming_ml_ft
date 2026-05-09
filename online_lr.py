import numpy as np

class OnlineLogisticRegression:
    def __init__(self, n_features, lr=0.1):
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.lr = lr

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        return self.sigmoid(X @ self.weights + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def update(self, X_batch, y_batch):
        preds = self.predict_proba(X_batch)
        error = preds - y_batch

        dw = (X_batch.T @ error) / len(X_batch)
        db = error.mean()

        self.weights -= self.lr * dw
        self.bias -= self.lr * db