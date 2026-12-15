"""Plot FD002 ablation and attribution results from the generated logs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEEDS = (42, 0, 1, 2, 3)
METRICS = ("precision", "recall", "f1", "roc_auc")
CONFIGS = {
    "Vanilla AE, global norm": "vanilla_global",
    "Vanilla AE, per-regime norm": "vanilla_regimenorm",
    "Regime-conditioned AE, global norm": "emb_global",
    "Regime-conditioned AE, per-regime norm": "emb_regimenorm",
}

output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

with Path("results/logs/fd002_ablation.json").open(encoding="utf-8") as f:
    ablation = json.load(f)

means = []
stds = []
for config in CONFIGS.values():
    rows = [ablation[f"{config}|{seed}"]["normalized_lam2.5"] for seed in SEEDS]
    means.append([np.mean([row[m] for row in rows]) for m in METRICS])
    stds.append([np.std([row[m] for row in rows], ddof=1) for m in METRICS])

x = np.arange(len(METRICS))
width = 0.19
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (name, vals, errors) in enumerate(zip(CONFIGS, means, stds)):
    ax.bar(
        x + (i - 1.5) * width,
        vals,
        width,
        yerr=errors,
        capsize=2,
        label=name,
    )
ax.set_xticks(x, [m.replace("_", "-").upper() for m in METRICS])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("FD002 detection performance (fixed λ = 2.5; mean ± SD, 5 seeds)")
ax.legend(ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(output_dir / "fd002_detection_performance.png", dpi=300)
plt.close(fig)

with Path("../results/logs/fd002_ae_attribution_v002_regimefix.json").open(encoding="utf-8") as f:
    attribution = json.load(f)["calibrated_units"]["top1_sensor_frequency"]
items = sorted(attribution.items(), key=lambda item: item[1])
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh([name.replace("_", " ") for name, _ in items], [count for _, count in items])
ax.set_xlabel("Alerts where the sensor is the top calibrated contributor")
fig.tight_layout()
fig.savefig(output_dir / "fd002_sensor_attribution.png", dpi=300)
plt.close(fig)
