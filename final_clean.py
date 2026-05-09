import time
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from generate_data import generate_data
from online_lr import OnlineLogisticRegression


def compute_gradient(model, X_batch, y_batch):
    preds = model.predict_proba(X_batch)
    error = preds - y_batch
    dw = (X_batch.T @ error) / len(X_batch)
    db = error.mean()
    return dw, db


def apply_update(model, dw, db):
    model.weights -= model.lr * dw
    model.bias -= model.lr * db


def gradient_fidelity_error(g_method, g_ideal, eps=1e-8):
    return np.linalg.norm(g_method - g_ideal) / (np.linalg.norm(g_ideal) + eps)


def weight_divergence(model, ideal_model):
    return np.linalg.norm(model.weights - ideal_model.weights)


def prediction_consistency(model, ideal_model, X_batch):
    pred_method = model.predict(X_batch)
    pred_ideal = ideal_model.predict(X_batch)
    return np.mean(pred_method == pred_ideal)


def run_experiment(mode="failure"):
    X, y = generate_data()

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    ideal_model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)
    test_model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

    batch_size = 120
    num_batches = len(X) // batch_size
    failure_batch = 10

    results = {
        "accuracy": [],
        "gradient_fidelity_error": [],
        "weight_divergence": [],
        "prediction_consistency": [],
        "recovery_latency": []
    }

    for i in range(num_batches):
        start = i * batch_size
        end = start + batch_size

        X_batch = X[start:end]
        y_batch = y[start:end]

        # Ideal model: no failure
        g_ideal, b_ideal = compute_gradient(ideal_model, X_batch, y_batch)
        apply_update(ideal_model, g_ideal, b_ideal)

        # Split batch into two worker chunks
        X1, X2 = np.array_split(X_batch, 2)
        y1, y2 = np.array_split(y_batch, 2)

        g1, b1 = compute_gradient(test_model, X1, y1)
        g2, b2 = compute_gradient(test_model, X2, y2)

        recovery_time = 0.0

        if mode == "failure" and i == failure_batch:
            print("Worker 2 FAILED - no recovery")
            g_method = g1
            b_method = b1

        elif mode == "coded" and i == failure_batch:
            print("Worker 2 FAILED - Gradient Coding recovery")

            coded_g = g1 + g2
            coded_b = b1 + b2

            t0 = time.time()
            recovered_g2 = coded_g - g1
            recovered_b2 = coded_b - b1
            t1 = time.time()

            recovery_time = t1 - t0

            g_method = (g1 + recovered_g2) / 2
            b_method = (b1 + recovered_b2) / 2

        else:
            g_method = (g1 + g2) / 2
            b_method = (b1 + b2) / 2

        apply_update(test_model, g_method, b_method)

        preds = test_model.predict(X_batch)
        acc = accuracy_score(y_batch, preds)

        results["accuracy"].append(acc)
        results["gradient_fidelity_error"].append(
            gradient_fidelity_error(g_method, g_ideal)
        )
        results["weight_divergence"].append(
            weight_divergence(test_model, ideal_model)
        )
        results["prediction_consistency"].append(
            prediction_consistency(test_model, ideal_model, X_batch)
        )
        results["recovery_latency"].append(recovery_time)

    return results


if __name__ == "__main__":
    failure_results = run_experiment("failure")
    coded_results = run_experiment("coded")

    print("Failure Avg Accuracy:", np.mean(failure_results["accuracy"]))
    print("Coded Avg Accuracy:", np.mean(coded_results["accuracy"]))