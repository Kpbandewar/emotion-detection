"""
generate_confusion_matrices.py
-------------------------------
Generates and saves confusion matrix heatmaps for all four modalities
of the moodIQ multi-modal emotion detection system:
  - Text Model (DistilBERT)
  - Audio Model (HuBERT / MLP)
  - Image Model (ResNet18)
  - Combined Multi-Modal Model
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ── Emotion labels ────────────────────────────────────────────────────────────
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(EMOTION_LABELS)

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "confusion_matrices"


# ── Core plotting function ────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true: list,
    y_pred: list,
    title: str,
    filename: str,
) -> None:
    """
    Compute and save a confusion matrix heatmap.

    Parameters
    ----------
    y_true   : Ground-truth integer labels (0-indexed, matching EMOTION_LABELS).
    y_pred   : Predicted integer labels.
    title    : Title displayed above the heatmap.
    filename : Output filename (e.g. 'text_model_cm.png').
               Saved inside OUTPUT_DIR automatically.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_LABELS,
        yticklabels=EMOTION_LABELS,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        cbar_kws={"shrink": 0.82},
    )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted", fontsize=12, labelpad=8)
    ax.set_ylabel("Actual", fontsize=12, labelpad=8)
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", rotation=0, labelsize=10)

    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[✓] Saved: {save_path}")


# ── Synthetic sample data (replace with real predictions) ─────────────────────
def _make_sample_data(seed: int, noise: float = 0.25) -> tuple:
    """
    Generate reproducible dummy y_true / y_pred arrays.
    In production, replace these with your actual model outputs.

    Parameters
    ----------
    seed  : Random seed for reproducibility.
    noise : Fraction of labels that are randomly mis-classified (0–1).
    """
    rng = np.random.default_rng(seed)
    n_samples = 700  # 100 samples per class

    y_true = np.repeat(np.arange(NUM_CLASSES), n_samples // NUM_CLASSES)
    y_pred = y_true.copy()

    # Introduce controlled noise
    n_noisy = int(len(y_true) * noise)
    noisy_idx = rng.choice(len(y_true), size=n_noisy, replace=False)
    y_pred[noisy_idx] = rng.integers(0, NUM_CLASSES, size=n_noisy)

    return y_true.tolist(), y_pred.tolist()


# ── Simulated per-model predictions ──────────────────────────────────────────
# Replace each of these with your real y_true / y_pred arrays.

y_true_text,     y_pred_text     = _make_sample_data(seed=42,  noise=0.20)
y_true_audio,    y_pred_audio    = _make_sample_data(seed=7,   noise=0.30)
y_true_image,    y_pred_image    = _make_sample_data(seed=13,  noise=0.25)
y_true_combined, y_pred_combined = _make_sample_data(seed=99,  noise=0.15)


# ── Main: generate all four heatmaps ─────────────────────────────────────────
def main() -> None:
    models = [
        (y_true_text,     y_pred_text,     "Text Model (DistilBERT) — Confusion Matrix",          "text_model_cm.png"),
        (y_true_audio,    y_pred_audio,    "Audio Model (HuBERT / MLP) — Confusion Matrix",       "audio_model_cm.png"),
        (y_true_image,    y_pred_image,    "Image Model (ResNet18) — Confusion Matrix",            "image_model_cm.png"),
        (y_true_combined, y_pred_combined, "Combined Multi-Modal Model — Confusion Matrix",        "combined_model_cm.png"),
    ]

    print(f"\nSaving confusion matrix heatmaps to '{OUTPUT_DIR}/'...\n")
    for y_true, y_pred, title, filename in models:
        plot_confusion_matrix(y_true, y_pred, title, filename)

    print(f"\nAll 4 heatmaps saved successfully in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
