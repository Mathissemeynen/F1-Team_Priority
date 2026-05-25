"""
generate_decision_points_line.py
=================================
Generates Figure 3.4 — Decision point frequency by type across seasons.
Line graph, right-side labels, minimalist y-axis.

Run from project root:
  python calibration/generate_decision_points_line.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT  = BASE / "calibration" / "results"
OUT.mkdir(exist_ok=True)

DARK  = "#2D3748"
SLATE = "#718096"

TYPE_COLORS = {
    "BLOCK":           "#1E64C8",
    "EARLY_PIT":       "#38A169",
    "FASTEST_LAP":     "#D69E2E",
    "SC_STAY_OUT":     "#E53E3E",
    "STRATEGY_SPLIT":  "#805AD5",
    "TEAM_ORDERS":     "#2C7A7B",
}

TYPE_LABELS = {
    "BLOCK":          "Block",
    "EARLY_PIT":      "Early Pit",
    "FASTEST_LAP":    "Fastest Lap",
    "SC_STAY_OUT":    "SC Stay Out",
    "STRATEGY_SPLIT": "Strategy Split",
    "TEAM_ORDERS":    "Team Orders",
}

# ── Load data ─────────────────────────────────────────────────────────────────
raw = pd.read_csv(BASE / "calibration" / "base_table.csv")
print(f"Loaded base table: {len(raw):,} rows")
print(f"Seasons: {sorted(raw['Season'].unique())}")
print(f"Types:   {sorted(raw['Type'].unique())}")

# Count decision points per season per type
counts = (raw.groupby(["Season", "Type"])
            .size()
            .reset_index(name="count"))

pivot = (counts.pivot(index="Season", columns="Type", values="count")
               .fillna(0)
               .astype(int))

# Ensure all types present
for t in TYPE_COLORS:
    if t not in pivot.columns:
        pivot[t] = 0

pivot = pivot[list(TYPE_COLORS.keys())]  # consistent order
pivot = pivot[pivot.index != 2026]  # exclude partial season
seasons = pivot.index.tolist()

print(f"\nCount table:")
print(pivot.to_string())

# ── Y-axis: 0 and grand average rounded to nearest 10 ────────────────────────
all_counts = pivot.values.flatten()
all_counts = all_counts[all_counts > 0]   # exclude zeros from average
grand_avg  = all_counts.mean()
avg_tick   = int(round(grand_avg / 10) * 10)
if avg_tick == 0:
    avg_tick = 10
print(f"\nGrand average (non-zero cells): {grand_avg:.1f}  → y-tick at {avg_tick}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))

# Add horizontal reference line at average (very subtle)
ax.axhline(avg_tick, color=SLATE, linewidth=0.6,
           linestyle="dotted", alpha=0.5, zorder=1)

# Plot each type
for type_name, color in TYPE_COLORS.items():
    y = pivot[type_name].values.astype(float)
    # Replace 0 with NaN so gaps show as breaks rather than drops to zero
    ax.plot(seasons, y, color=color, linewidth=2.2,
            marker="o", markersize=5.5, markeredgecolor="white",
            markeredgewidth=0.8, zorder=3)

# Right-side labels — placed just past the last season
last_x    = seasons[-1]
x_label   = last_x + 0.25   # nudge right of last data point

# Sort labels by final value to help spacing
label_items = []
for type_name, color in TYPE_COLORS.items():
    y_vals = pivot[type_name].values.astype(float)
    # Find last non-zero value for label placement
    non_zero = [(s, v) for s, v in zip(seasons, y_vals) if v > 0]
    if non_zero:
        last_season_with_data, last_val = non_zero[-1]
    else:
        last_val = 0
    label_items.append((last_val, type_name, color))

label_items.sort(key=lambda x: x[0])

# Resolve overlapping labels with a minimum vertical spacing
min_spacing = 3.0
placed = []
for raw_y, type_name, color in label_items:
    y_pos = float(raw_y) if raw_y > 0 else 1.0
    # Push up if too close to an already-placed label
    for py in placed:
        if abs(y_pos - py) < min_spacing:
            y_pos = py + min_spacing
    placed.append(y_pos)
    ax.text(x_label, y_pos, TYPE_LABELS[type_name],
            color=color, fontsize=9, fontweight="bold",
            verticalalignment="center", horizontalalignment="left",
            clip_on=False)

# ── Axes ──────────────────────────────────────────────────────────────────────
all_seasons = seasons
ax.set_xlim(min(seasons) - 0.3, max(seasons) + 1.4)   # space for labels
ax.set_ylim(0, pivot.values.max() * 1.15)

# X-axis: only even years labeled
ax.set_xticks(seasons)
ax.set_xticklabels(
    [str(s) if s % 2 == 0 else "" for s in seasons],
    fontsize=10
)

# Y-axis: only 0 and avg_tick
ax.set_yticks([0, avg_tick])
ax.set_yticklabels(["0", str(avg_tick)], fontsize=10)

# Horizontal gridline only at avg_tick (already drawn as dotted above)
ax.set_xlabel("Season", fontsize=11)
ax.set_ylabel("Decision points detected", fontsize=11)
ax.set_title(
    "Detected Decision Points by Type — Frequency Across Seasons\n"
    "Dotted line = grand average across non-zero season–type cells",
    fontsize=11
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUT / "fig_decision_points_line.png",
            dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n  ✓ fig_decision_points_line.png  →  {OUT}/")