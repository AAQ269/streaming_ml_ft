from pyspark.sql import SparkSession
from generate_data import generate_data
from online_lr import OnlineLogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
import numpy as np
import time

spark = SparkSession.builder \
    .appName("SparkMatrixGradientCoding") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


# -------------------------
# Helper Functions
# -------------------------

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def compute_gradient(weights, bias, X_part, y_part):
    preds = sigmoid(X_part @ weights + bias)
    error = preds - y_part

    dw = (X_part.T @ error) / len(X_part)
    db = error.mean()

    return dw, db


def apply_update(model, dw, db):
    model.weights -= model.lr * dw
    model.bias -= model.lr * db


def gradient_fidelity_error(g_recovered, g_ideal, eps=1e-8):
    return np.linalg.norm(g_recovered - g_ideal) / (np.linalg.norm(g_ideal) + eps)


def weight_divergence(model, ideal_model):
    return np.linalg.norm(model.weights - ideal_model.weights)


def prediction_consistency(model, ideal_model, X_batch):
    pred_model = model.predict(X_batch)
    pred_ideal = ideal_model.predict(X_batch)
    return np.mean(pred_model == pred_ideal)


# -------------------------
# Data
# -------------------------

X, y = generate_data()

scaler = StandardScaler()
X = scaler.fit_transform(X)

n_features = X.shape[1]

ideal_model = OnlineLogisticRegression(n_features=n_features, lr=0.1)
gc_model = OnlineLogisticRegression(n_features=n_features, lr=0.1)

batch_size = 120
num_batches = len(X) // batch_size

failure_batch = 10
failed_worker = 1   # Worker 2


# -------------------------
# Matrix-Based Coding Setup
# -------------------------
# Original gradients: g1, g2
#
# Worker 1: 1*g1 + 0*g2
# Worker 2: 0*g1 + 1*g2
# Worker 3: 1*g1 + 1*g2
#
# Any 2 out of 3 workers can recover g1 and g2.

A = np.array([
    [1, 0],
    [0, 1],
    [1, 1]
], dtype=float)


# -------------------------
# Results Storage
# -------------------------

accuracy_list = []
gradient_error_list = []
weight_divergence_list = []
prediction_consistency_list = []
recovery_latency_list = []
loss_list = []


# -------------------------
# Main Loop
# -------------------------

for batch_idx in range(num_batches):

    start = batch_idx * batch_size
    end = start + batch_size

    X_batch = X[start:end]
    y_batch = y[start:end]

    # Split batch into two original gradient blocks
    X1, X2 = np.array_split(X_batch, 2)
    y1, y2 = np.array_split(y_batch, 2)

    # -------------------------
    # Ideal Model Update
    # -------------------------
    ideal_dw, ideal_db = compute_gradient(
        ideal_model.weights.copy(),
        ideal_model.bias,
        X_batch,
        y_batch
    )

    apply_update(ideal_model, ideal_dw, ideal_db)

    # -------------------------
    # Compute original gradients g1, g2
    # -------------------------
    weights = gc_model.weights.copy()
    bias = gc_model.bias

    g1, b1 = compute_gradient(weights, bias, X1, y1)
    g2, b2 = compute_gradient(weights, bias, X2, y2)

    original_gradients = [g1, g2]
    original_biases = [b1, b2]

    # -------------------------
    # Create coded tasks using encoding matrix A
    # -------------------------
    tasks = []

    for worker_id in range(3):
        coeffs = A[worker_id]
        tasks.append((worker_id, coeffs.tolist()))

    rdd = spark.sparkContext.parallelize(tasks, numSlices=3)

    def compute_coded_worker(task):
        """
        Computes coded gradient for a worker using encoding coefficients.

        Includes:
        - Worker failure simulation
        - Straggler delay
        - Optional corrupted gradient noise
        """

        worker_id, coeffs = task
        coeffs = np.array(coeffs, dtype=float)

        # Straggler simulation
        if np.random.rand() < 0.3:
            time.sleep(np.random.uniform(0.01, 0.05))

        # Failure simulation
        if batch_idx == failure_batch and worker_id == failed_worker:
            return ("FAILED", worker_id, None, None, coeffs)

        # Matrix-based coded gradient
        coded_g = (
            coeffs[0] * original_gradients[0]
            + coeffs[1] * original_gradients[1]
        )

        coded_b = (
            coeffs[0] * original_biases[0]
            + coeffs[1] * original_biases[1]
        )

        # Optional noise to simulate imperfect worker output
        if np.random.rand() < 0.2:
            noise = np.random.normal(0, 0.05, size=coded_g.shape)
            coded_g = coded_g + noise
            coded_b = coded_b + np.random.normal(0, 0.01)

        return ("OK", worker_id, coded_g, coded_b, coeffs)

    worker_outputs = rdd.map(compute_coded_worker).collect()

    available = [w for w in worker_outputs if w[0] == "OK"]

    if batch_idx == failure_batch:
        print(f"Worker {failed_worker + 1} FAILED at batch {failure_batch}!")

    # -------------------------
    # Decode using any k=2 available workers
    # -------------------------
    selected = available[:2]

    if len(selected) < 2:
        print(f"Batch {batch_idx + 1}: Not enough workers for recovery.")
        continue

    B = np.array([w[4] for w in selected], dtype=float)
    Y_g = np.array([w[2] for w in selected])
    Y_b = np.array([w[3] for w in selected])

    t0 = time.time()

    B_inv = np.linalg.inv(B)

    recovered_g = B_inv @ Y_g
    recovered_b = B_inv @ Y_b

    t1 = time.time()

    recovery_latency = t1 - t0 if batch_idx == failure_batch else 0.0

    if batch_idx == failure_batch:
        print(
            f"Recovered gradients using matrix decoding in "
            f"{recovery_latency * 1000:.6f} ms"
        )

    recovered_g1 = recovered_g[0]
    recovered_g2 = recovered_g[1]

    recovered_b1 = recovered_b[0]
    recovered_b2 = recovered_b[1]

    global_dw = (recovered_g1 + recovered_g2) / 2
    global_db = (recovered_b1 + recovered_b2) / 2

    # -------------------------
    # Apply GC update
    # -------------------------
    apply_update(gc_model, global_dw, global_db)

    # -------------------------
    # Metrics
    # -------------------------
    preds = gc_model.predict(X_batch)
    acc = accuracy_score(y_batch, preds)

    probs = gc_model.predict_proba(X_batch)
    loss = log_loss(y_batch, probs, labels=[0, 1])

    grad_err = gradient_fidelity_error(global_dw, ideal_dw)
    w_div = weight_divergence(gc_model, ideal_model)
    pred_cons = prediction_consistency(gc_model, ideal_model, X_batch)

    accuracy_list.append(acc)
    gradient_error_list.append(grad_err)
    weight_divergence_list.append(w_div)
    prediction_consistency_list.append(pred_cons)
    recovery_latency_list.append(recovery_latency)
    loss_list.append(loss)

    print(
        f"Batch {batch_idx + 1}/{num_batches} | "
        f"Acc: {acc:.4f} | "
        f"GradErr: {grad_err:.6f} | "
        f"WDiv: {w_div:.6f} | "
        f"PredCons: {pred_cons:.4f}"
    )

spark.stop()


# -------------------------
# Summary
# -------------------------

print("\n===== Summary =====")
print(f"Average Accuracy: {np.mean(accuracy_list):.4f}")
print(f"Average Gradient Fidelity Error: {np.mean(gradient_error_list):.6f}")
print(f"Average Weight Divergence: {np.mean(weight_divergence_list):.6f}")
print(f"Average Prediction Consistency: {np.mean(prediction_consistency_list):.4f}")
print(f"Failure Recovery Latency: {recovery_latency_list[failure_batch] * 1000:.6f} ms")