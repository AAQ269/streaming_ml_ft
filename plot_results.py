import matplotlib.pyplot as plt

from stream_train import run_baseline
from stream2_train import run_distributed
from failure_simulation import run_failure
from coded_recovery import run_coded

# تشغيل التجارب
baseline = run_baseline()
distributed = run_distributed()
failure = run_failure()
coded = run_coded()

# =========================
# الرسم 1: Full Comparison
# =========================
plt.figure(figsize=(12,6))

plt.plot(baseline, label="Baseline ", linewidth=2)
plt.plot(distributed, label="Distributed ", linewidth=2)
plt.plot(failure, label="Failure ", linewidth=2)
plt.plot(coded, label="Gradient Coding ", linewidth=2)

plt.xlabel("Batch")
plt.ylabel("Accuracy")
plt.title("End-to-End Comparison of Streaming ML System")

plt.legend()
plt.grid()

plt.savefig("full_comparison.png", dpi=300)
print("Full comparison plot saved ")

# =========================
#  الرسم 2: Zoom على الفشل
# =========================
failure_point = 10

plt.figure(figsize=(8,4))

plt.plot(failure, label="Failure ", linewidth=2, color="red")
plt.plot(coded, label="Gradient Coding ", linewidth=2, color="green")

# خط يحدد لحظة الفشل
plt.axvline(x=failure_point, color='black', linestyle='--', label="Failure Event")

# تكبير المنطقة حول الفشل
plt.xlim(failure_point - 3, failure_point + 8)

plt.xlabel("Batch")
plt.ylabel("Accuracy")
plt.title("Recovery Behavior After Failure")

plt.legend()
plt.grid()

plt.savefig("zoom_recovery.png", dpi=300)
print("Zoom recovery plot saved 🔍")