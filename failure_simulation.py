from sklearn.metrics import accuracy_score
from generate_data import generate_data
from online_lr import OnlineLogisticRegression
import numpy as np

def run_failure():
    X, y = generate_data()

    model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

    batch_size = 120
    num_workers = 3
    num_batches = len(X) // batch_size

    accuracies = []

    for i in range(num_batches):
        start = i * batch_size
        end = start + batch_size

        X_batch = X[start:end]
        y_batch = y[start:end]

        X_splits = np.array_split(X_batch, num_workers)
        y_splits = np.array_split(y_batch, num_workers)

        gradients = []

        for w in range(num_workers):
            # FAILURE SIMULATION
            if i == 10 and w == 1:
                print("Worker 2 FAILED!")
                continue

            X_w = X_splits[w]
            y_w = y_splits[w]

            preds = model.predict_proba(X_w)
            error = preds - y_w

            dw = (X_w.T @ error) / len(X_w)
            gradients.append(dw)

        if len(gradients) == 0:
            continue

        global_gradient = sum(gradients) / len(gradients)

        model.weights -= model.lr * global_gradient

        preds = model.predict(X_batch)
        acc = accuracy_score(y_batch, preds)

        accuracies.append(acc)

        print(f"Batch {i+1}/{num_batches} - Accuracy: {acc:.4f}")

    return accuracies