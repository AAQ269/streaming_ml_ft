from sklearn.metrics import accuracy_score
from generate_data import generate_data
from online_lr import OnlineLogisticRegression

def run_baseline():
    X, y = generate_data()

    model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

    batch_size = 100
    num_batches = len(X) // batch_size

    accuracies = []  

    for i in range(num_batches):
        start = i * batch_size
        end = start + batch_size

        X_batch = X[start:end]
        y_batch = y[start:end]

        model.update(X_batch, y_batch)

        preds = model.predict(X_batch)
        acc = accuracy_score(y_batch, preds)

        accuracies.append(acc)  

        print(f"Batch {i+1}/{num_batches} - Accuracy: {acc:.4f}")

    return accuracies 