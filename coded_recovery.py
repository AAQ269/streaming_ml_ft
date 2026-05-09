from sklearn.metrics import accuracy_score
from generate_data import generate_data
from online_lr import OnlineLogisticRegression
import numpy as np

def run_coded():
    X, y = generate_data()

    model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

    batch_size = 120
    num_batches = len(X) // batch_size

    accuracies = [] 

    for i in range(num_batches):
        start = i * batch_size
        end = start + batch_size

        X_batch = X[start:end]
        y_batch = y[start:end]

        # تقسيم لجزئين
        X1, X2 = np.array_split(X_batch, 2)
        y1, y2 = np.array_split(y_batch, 2)

        def compute_grad(X_w, y_w):
            preds = model.predict_proba(X_w)
            error = preds - y_w
            return (X_w.T @ error) / len(X_w)

        g1 = compute_grad(X1, y1)
        g2 = compute_grad(X2, y2)

        # coded gradient
        g3 = g1 + g2

        # simulate failure
        if i == 10:
            print("Worker 2 FAILED!")
            g2 = g3 - g1
            print("Recovered missing gradient!")

        global_gradient = (g1 + g2) / 2

        model.weights -= model.lr * global_gradient

        preds = model.predict(X_batch)
        acc = accuracy_score(y_batch, preds)

        accuracies.append(acc)  

        print(f"Batch {i+1}/{num_batches} - Accuracy: {acc:.4f}")

    return accuracies  