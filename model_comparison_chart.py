"""
model_comparison_chart.py
--------------------------
Bar chart comparing multimodal emotion recognition models
across accuracy, with modality labels displayed above each bar.
"""

import os
import matplotlib.pyplot as plt

# ── Dataset ───────────────────────────────────────────────────────────────────
models = [
    "Poria et al. (2017)",
    "Zadeh et al. (2017)",
    "Baltrusaitis et al. (2019)",
    "Proposed System",
]

modalities = [
    "Text + Audio + Video",
    "Text + Audio + Video",
    "Text + Audio + Image",
    "Text + Audio + Image",
]

accuracy = [78, 80, 82, 92]

# ── Output setup ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output_graphs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "model_comparison.png")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7))

x_positions = range(len(models))
bars = ax.bar(x_positions, accuracy)

# Accuracy value on top of each bar
for bar, acc in zip(bars, accuracy):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{acc}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

# Modality label just above the accuracy value
for bar, modality in zip(bars, modalities):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2.2,
        modality,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
        style="italic",
    )

# Axes labels and title
ax.set_title(
    "Comparison of Multimodal Emotion Recognition Models",
    fontsize=14,
    fontweight="bold",
    pad=16,
)
ax.set_xlabel("Models Used", fontsize=12, labelpad=10)
ax.set_ylabel("Accuracy (%)", fontsize=12, labelpad=10)

# X-axis ticks
ax.set_xticks(list(x_positions))
ax.set_xticklabels(models, rotation=15, ha="right", fontsize=10)

# Y-axis range — leave headroom for labels
ax.set_ylim(0, max(accuracy) + 12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}%"))

ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"[✓] Chart saved: {OUTPUT_FILE}")
