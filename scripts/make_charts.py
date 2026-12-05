"""Charts for the README, drawn from results/ (no hand-typed numbers)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
st = json.loads((ROOT / "results" / "replay_2025_2026.json").read_text())
m = st["months"]
x = [r["month"] for r in m]
lines = [("frozen_no_refresh", "Trained once, history never refreshed", "#B8B8B8", "--"),
         ("building_rule", "Building rule (baseline)", "#C8963E", ":"),
         ("frozen", "Trained once, history refreshed daily", "#7FA7C9", "-"),
         ("monthly", "Retrained monthly + daily refresh", "#1B4F72", "-")]
fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
for key, label, color, ls in lines:
    ax.plot(x, [r[key] for r in m], ls, color=color, lw=2.6 if key == "monthly" else 1.8, marker="o", ms=3.5, label=label)
ax.set_ylabel("Median absolute % error (lower is better)")
ax.set_title("Replaying 2025-26 month by month: what keeps a price model accurate", loc="left", fontsize=13, weight="bold")
ax.set_xticks(x[::3])
ax.grid(axis="y", alpha=0.25)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
out = ROOT / "docs" / "replay.png"
fig.savefig(out)
print("wrote", out)
