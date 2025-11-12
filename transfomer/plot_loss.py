# plot_loss.py
#
# Usage:
#   python plot_loss.py            # uses ./training_log.json
#   python plot_loss.py path/to/training_log.json
#
# Produces:
#   - training_loss.png (RMSE curves + LR)
#   - shows the plot interactively (if supported)

import json
import sys
import os
import matplotlib.pyplot as plt


def load_logs(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Log file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Log file must contain a list of records.")
    return data


def extract_series(logs):
    epochs = []
    train_rmse = []
    val_rmse = []
    lrs = []

    for entry in logs:
        # be robust to missing keys
        epochs.append(entry.get("epoch"))
        train_rmse.append(entry.get("train_RMSE"))
        val_rmse.append(entry.get("val_RMSE"))
        lrs.append(entry.get("lr", None))

    return epochs, train_rmse, val_rmse, lrs


def plot_loss(epochs, train_rmse, val_rmse, lrs, out_path="training_loss.png"):
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # RMSE curves
    line_train, = ax1.plot(epochs, train_rmse, label="Train RMSE")
    line_val, = ax1.plot(epochs, val_rmse, label="Val RMSE", linestyle="--")

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("RMSE")
    ax1.grid(True, alpha=0.3)

    lines = [line_train, line_val]
    labels = ["Train RMSE", "Val RMSE"]

    # Optional: plot LR on secondary axis if present
    if any(lr is not None for lr in lrs):
        ax2 = ax1.twinx()
        line_lr, = ax2.plot(epochs, lrs, label="Learning Rate", alpha=0.4)
        ax2.set_ylabel("Learning Rate")
        lines.append(line_lr)
        labels.append("Learning Rate")

    ax1.legend(lines, labels, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

    # Show interactively if possible
    try:
        plt.show()
    except Exception:
        pass


def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else "training_log.json"
    logs = load_logs(log_path)
    epochs, train_rmse, val_rmse, lrs = extract_series(logs)
    plot_loss(epochs, train_rmse, val_rmse, lrs)


if __name__ == "__main__":
    main()
