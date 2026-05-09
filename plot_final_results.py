import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from final_clean import run_experiment


failure = run_experiment("failure")
coded = run_experiment("coded")

metrics = {
    "accuracy": "Accuracy",
    "gradient_fidelity_error": "Gradient Fidelity Error",
    "weight_divergence": "Weight Divergence from Ideal Model",
    "prediction_consistency": "Prediction Consistency with Ideal Model",
    "recovery_latency": "Recovery Latency"
}

for key, title in metrics.items():
    plt.figure(figsize=(10, 5))

    plt.plot(failure[key], label="Failure without Recovery")
    plt.plot(coded[key], label="Gradient Coding Recovery")

    plt.axvline(x=10, linestyle="--", label="Failure Event")

    plt.xlabel("Batch")
    plt.ylabel(title)
    plt.title(title)
    plt.legend()
    plt.grid(True)

    filename = f"{key}.png"
    plt.savefig(filename, dpi=300)
    print(f"Saved: {filename}")