from pyspark.sql import SparkSession
from generate_data import generate_data
from online_lr import OnlineLogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import numpy as np

spark = SparkSession.builder \
    .appName("SparkFailureSimulation") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

X, y = generate_data()

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = OnlineLogisticRegression(n_features=X.shape[1], lr=0.1)

batch_size = 120
num_partitions = 3
num_batches = len(X) // batch_size

failure_batch = 10
failed_partition = 1

for i in range(num_batches):

    start = i * batch_size
    end = start + batch_size

    X_batch = X[start:end]
    y_batch = y[start:end]

    batch_data = list(zip(X_batch.tolist(), y_batch.tolist()))

    rdd = spark.sparkContext.parallelize(batch_data, numSlices=num_partitions)

    weights = model.weights.copy()
    bias = model.bias

    def compute_partition_gradient(partition_index, partition):
        data = list(partition)

        # Simulate permanent gradient loss
        if i == failure_batch and partition_index == failed_partition:
            return [("FAILED", None, None, 0)]

        if not data:
            return []

        X_part = np.array([row[0] for row in data])
        y_part = np.array([row[1] for row in data])

        preds = 1 / (1 + np.exp(-(X_part @ weights + bias)))
        error = preds - y_part

        dw = (X_part.T @ error) / len(X_part)
        db = error.mean()

        return [("OK", dw, db, len(data))]

    partials = rdd.mapPartitionsWithIndex(compute_partition_gradient).collect()

    if i == failure_batch:
        print(f"Worker {failed_partition + 1} FAILED at batch {failure_batch}!")

    # Remove failed gradients from aggregation
    valid_partials = [p for p in partials if p[0] == "OK"]

    total_n = sum(p[3] for p in valid_partials)

    if total_n == 0:
        print(f"Batch {i+1}/{num_batches} - All workers failed, skipping update")
        continue

    global_dw = sum(p[1] * p[3] for p in valid_partials) / total_n
    global_db = sum(p[2] * p[3] for p in valid_partials) / total_n

    model.weights -= model.lr * global_dw
    model.bias -= model.lr * global_db

    preds = model.predict(X_batch)
    acc = accuracy_score(y_batch, preds)

    print(f"Batch {i+1}/{num_batches} - Failure Accuracy: {acc:.4f}")

spark.stop()