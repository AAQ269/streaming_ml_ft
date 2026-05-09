from pyspark.sql import SparkSession
from generate_data import generate_data
from online_lr import OnlineLogisticRegression

import numpy as np
import time
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# =========================
# Spark Setup
# =========================
spark = SparkSession.builder \
    .appName("GC vs Failure Comparison") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
sc = spark.sparkContext

# =========================
# Data
# =========================
X, y = generate_data(n_samples=2000)
scaler = StandardScaler()
X = scaler.fit_transform(X)

n_features = X.shape[1]   # FIX 1: تعريف n_features قبل استخدامه

batch_size = 50
num_batches = len(X) // batch_size

# =========================
# Helper — compute gradient manually
# (لأن OnlineLogisticRegression ما عندها compute_gradients)
# =========================
def compute_gradients(model, X_batch, y_batch):
    preds = model.predict_proba(X_batch)
    error = preds - y_batch
    dw = (X_batch.T @ error) / len(X_batch)
    db = error.mean()
    return dw, db

def apply_update(model, dw, db):
    model.weights -= model.lr * dw
    model.bias    -= model.lr * db

# =========================
# Models
# =========================
model_fail  = OnlineLogisticRegression(n_features=n_features, lr=0.1)
model_gc    = OnlineLogisticRegression(n_features=n_features, lr=0.1)
model_ideal = OnlineLogisticRegression(n_features=n_features, lr=0.1)

# =========================
# GC Encoding Matrix (2-of-3)
# Worker 0: g0
# Worker 1: g1
# Worker 2: g0 + g1  (coded)
# =========================
B = np.array([
    [1, 0],
    [0, 1],
    [1, 1]
], dtype=float)

failure_batch = 10
failed_worker = 1   # Worker 3 (coded) — أو غيّريها لـ 1 لتجربة worker عادي

# =========================
# Metrics storage
# =========================
grad_err_fail_list  = []
grad_err_gc_list    = []
wdiv_fail_list      = []
wdiv_gc_list        = []
pred_cons_fail_list = []
pred_cons_gc_list   = []
latency_gc_list     = []

# =========================
# Main Loop
# =========================
for i in range(num_batches):

    X_batch = X[i*batch_size:(i+1)*batch_size]
    y_batch = y[i*batch_size:(i+1)*batch_size]

    # ── Ideal update (full batch, no failure) ──
    ideal_g, ideal_b = compute_gradients(model_ideal, X_batch, y_batch)
    apply_update(model_ideal, ideal_g, ideal_b)

    # ── Split into 2 data partitions ──
    split_X = np.array_split(X_batch, 2)
    split_y = np.array_split(y_batch, 2)

    # حساب g0, g1 من model_gc
    grads  = []
    biases = []
    for j in range(2):
        g, b = compute_gradients(model_gc, split_X[j], split_y[j])
        grads.append(g)
        biases.append(b)

    # ─────────────────────────────────────────
    # CASE 1: FAILURE WITHOUT RECOVERY
    # ─────────────────────────────────────────
    grads_fail  = [g.copy() for g in grads]
    biases_fail = biases.copy()

    if i == failure_batch:
        print(f"\n[Batch {i}] Worker FAILED — No Recovery\n")
        grads_fail[failed_worker % 2]  = np.zeros_like(grads_fail[0])
        biases_fail[failed_worker % 2] = 0.0

    avg_g_fail = np.mean(grads_fail, axis=0)
    avg_b_fail = float(np.mean(biases_fail))
    apply_update(model_fail, avg_g_fail, avg_b_fail)

    # ─────────────────────────────────────────
    # CASE 2: GRADIENT CODING via Spark RDD
    # ─────────────────────────────────────────
    # نمرر copies من grads/biases كـ broadcast-safe lists
    grads_list  = [g.tolist() for g in grads]
    biases_list = list(biases)
    B_list      = B.tolist()
    _i          = i   # capture loop variable

    tasks = [(worker_id, B_list[worker_id]) for worker_id in range(3)]

    def compute_coded(task):
        import numpy as _np
        worker_id, coeffs = task
        coeffs = _np.array(coeffs)
        _grads  = [_np.array(g) for g in grads_list]
        _biases = biases_list

        # Failure simulation
        if _i == failure_batch and worker_id == failed_worker:
            return ("FAILED", worker_id, None, None, coeffs.tolist())

        coded_g = coeffs[0]*_grads[0] + coeffs[1]*_grads[1]
        coded_b = float(coeffs[0]*_biases[0] + coeffs[1]*_biases[1])

        return ("OK", worker_id, coded_g.tolist(), coded_b, coeffs.tolist())

    worker_outputs = sc.parallelize(tasks, numSlices=3).map(compute_coded).collect()

    valid = [r for r in worker_outputs if r[0] == "OK"]

    if i == failure_batch:
        print(f"[Batch {i}] Worker {failed_worker} FAILED — Recovering via matrix decoding...")

    # Decode using any k=2 available workers
    t0 = time.time()
    selected = valid[:2]

    B_sub     = np.array([r[4] for r in selected], dtype=float)   # 2×2 sub-matrix
    G_sub     = np.array([r[2] for r in selected], dtype=float)   # 2×n_features
    b_sub     = np.array([r[3] for r in selected], dtype=float)   # 2,

    B_inv     = np.linalg.inv(B_sub)
    decoded_g = B_inv @ G_sub          # → shape (2, n_features): [g0_rec, g1_rec]
    decoded_b = B_inv @ b_sub          # → shape (2,)

    recovered_g = (decoded_g[0] + decoded_g[1]) / 2
    recovered_b = float((decoded_b[0] + decoded_b[1]) / 2)

    latency = (time.time() - t0) * 1000
    latency_gc_list.append(latency)

    if i == failure_batch:
        print(f"[Batch {i}] Recovery done in {latency:.4f} ms\n")

    apply_update(model_gc, recovered_g, recovered_b)

    # ─────────────────────────────────────────
    # METRICS
    # ─────────────────────────────────────────
    # Gradient Error
    grad_err_fail_list.append(np.linalg.norm(avg_g_fail - ideal_g))
    grad_err_gc_list.append(np.linalg.norm(recovered_g - ideal_g))

    # Weight Divergence   FIX 2: .weights لا .w
    wdiv_fail_list.append(np.linalg.norm(model_fail.weights  - model_ideal.weights))
    wdiv_gc_list.append(  np.linalg.norm(model_gc.weights    - model_ideal.weights))

    # Prediction Consistency
    pred_ideal = model_ideal.predict(X_batch)
    pred_fail  = model_fail.predict(X_batch)
    pred_gc    = model_gc.predict(X_batch)

    pred_cons_fail_list.append(np.mean(pred_fail == pred_ideal))
    pred_cons_gc_list.append(  np.mean(pred_gc   == pred_ideal))

    acc_fail = accuracy_score(y_batch, pred_fail)
    acc_gc   = accuracy_score(y_batch, pred_gc)

    print(f"Batch {i+1:02d}/{num_batches} | "
          f"Fail Acc: {acc_fail:.4f} | GC Acc: {acc_gc:.4f} | "
          f"Fail GradErr: {grad_err_fail_list[-1]:.4f} | "
          f"GC GradErr: {grad_err_gc_list[-1]:.4f}")

spark.stop()

# =========================
# FINAL RESULTS
# =========================
print("\n" + "="*48)
print("  FINAL RESULTS")
print("="*48)
print(f"\nGradient Error")
print(f"  Failure      : {np.mean(grad_err_fail_list):.6f}")
print(f"  Gradient Code: {np.mean(grad_err_gc_list):.6f}")

print(f"\nWeight Divergence")
print(f"  Failure      : {np.mean(wdiv_fail_list):.6f}")
print(f"  Gradient Code: {np.mean(wdiv_gc_list):.6f}")

print(f"\nPrediction Consistency")
print(f"  Failure      : {np.mean(pred_cons_fail_list):.4f}")
print(f"  Gradient Code: {np.mean(pred_cons_gc_list):.4f}")

print(f"\nAvg Recovery Latency (GC): {np.mean(latency_gc_list):.4f} ms")