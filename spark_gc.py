from pyspark.sql import SparkSession
from generate_data import generate_data
from online_lr import OnlineLogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import numpy as np
import time

spark = SparkSession.builder \
    .appName("SparkGradientCodingRecovery") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

X, y = generate_data()

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

batch_size = 120
num_batches = len(X) // batch_size

failure_batch = 10

for i in range(num_batches):
    start = i * batch_size
    end = start + batch_size

    X_batch = X[start:end]
    y_batch = y[start:end]

    # Split batch into two real gradient chunks
    X1, X2 = np.array_split(X_batch, 2)
    y1, y2 = np.array_split(y_batch, 2)

    weights = model.weights.copy()
    bias = model.bias

    # Prepare Spark tasks:
    # Worker 1 computes g1
    # Worker 2 computes g2
    # Worker 3 computes coded gradient g3 = g1 + g2
    tasks = [
        ("g1", X1.tolist(), y1.tolist()),
        ("g2", X2.tolist(), y2.tolist()),
        ("coded", X_batch.tolist(), y_batch.tolist())
    ]

    rdd = spark.sparkContext.parallelize(tasks, numSlices=3)

    def compute_task(task):
        task_type, X_part_list, y_part_list = task

        X_part = np.array(X_part_list)
        y_part = np.array(y_part_list)

        preds = 1 / (1 + np.exp(-(X_part @ weights + bias)))
        error = preds - y_part

        dw = (X_part.T @ error) / len(X_part)
        db = error.mean()

        # For coded worker, compute equivalent g1 + g2.
        # Since X_batch contains both halves, its average gradient is (g1+g2)/2.
        # So multiply by 2 to get g1 + g2.
        if task_type == "coded":
            dw = 2 * dw
            db = 2 * db

        return (task_type, dw, db)

    results = rdd.map(compute_task).collect()

    result_dict = {name: (dw, db) for name, dw, db in results}

    g1, b1 = result_dict["g1"]
    g2, b2 = result_dict["g2"]
    coded_g, coded_b = result_dict["coded"]

    recovery_time = 0.0

    # Simulate worker 2 failure
    if i == failure_batch:
        print(f"Worker 2 FAILED at batch {failure_batch}!")

        # Recover g2 using coded gradient:
        # coded = g1 + g2  =>  g2 = coded - g1
        t0 = time.time()
        g2 = coded_g - g1
        b2 = coded_b - b1
        t1 = time.time()

        recovery_time = t1 - t0
        print(f"Recovered missing gradient in {recovery_time * 1000:.6f} ms")

    global_dw = (g1 + g2) / 2
    global_db = (b1 + b2) / 2

    model.weights -= model.lr * global_dw
    model.bias -= model.lr * global_db

    preds = model.predict(X_batch)
    acc = accuracy_score(y_batch, preds)

    print(f"Batch {i+1}/{num_batches} - Spark GC Accuracy: {acc:.4f}")

spark.stop()