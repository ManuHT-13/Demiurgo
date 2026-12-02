"""Tables and figures for results/stitching_small_cnn (see stitch_small_cnn.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from demiurgo.data.shapes3d import FACTOR_COLUMNS
from demiurgo.models.small_cnn import FACTOR_SIZES, STAGES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stitching_small_cnn"
MAP_ORDER = ["procrustes", "whitened", "affine", "random", "shuffled"]
SHORT = {f: f.replace("_hue", "").replace("orientation", "orient") for f in FACTOR_COLUMNS}


def load():
    s = pd.read_csv(OUT / "stitching.csv")
    p = pd.read_csv(OUT / "probes.csv")
    chance = {f: 1 / n for f, n in FACTOR_SIZES.items()}
    s["chance"] = s.factor.map(chance)
    p["chance"] = p.factor.map(chance)
    # Normalised accuracy: 0 = chance, 1 = perfect.
    s["norm"] = (s.accuracy - s.chance) / (1 - s.chance)
    p["norm"] = (p.probe_accuracy - p.chance) / (1 - p.chance)
    return s, p


def donor_factor(name: str) -> str | None:
    for f in FACTOR_COLUMNS:
        if name.startswith(f"spec_{f}_"):
            return f
    return None


def heatmaps(s, p, receiver="multi_s0"):
    """Rows: donors. Columns: factors read by the receiver. One panel per map/stage."""
    donors = [d for d in s.donor.unique() if d != receiver]
    maps = ["procrustes", "whitened", "affine"]
    fig, axes = plt.subplots(len(maps) + 1, len(STAGES), figsize=(3.2 * len(STAGES), 3.0 * (len(maps) + 1)))
    for j, stage in enumerate(STAGES):
        for i, kind in enumerate(["probe", *maps]):
            ax = axes[i, j]
            if kind == "probe":
                t = p[p.stage == stage].pivot(index="model", columns="factor", values="norm")
            else:
                q = s[(s.stage == stage) & (s.receiver == receiver) & (s.map == kind)]
                t = q.pivot(index="donor", columns="factor", values="norm")
            t = t.reindex(index=donors, columns=list(FACTOR_COLUMNS))
            ax.imshow(t.values, vmin=0, vmax=1, cmap="viridis")
            for (r, c), v in np.ndenumerate(t.values):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v < 0.6 else "black")
            ax.set_xticks(range(6), [SHORT[f] for f in FACTOR_COLUMNS], rotation=60, fontsize=7)
            ax.set_yticks(range(len(donors)), donors if j == 0 else [], fontsize=7)
            ax.set_title(f"{stage} · {kind}", fontsize=8)
    fig.suptitle(f"Normalised accuracy (0 = chance). Probe = what the donor contains; "
                 f"maps = what {receiver} reads after stitching", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"heatmaps_{receiver}.png", dpi=130)
    plt.close(fig)


def off_target_summary(s, p, receiver="multi_s0"):
    """For specialist donors: mean transfer of the factor they trained on vs the others."""
    q = s[(s.receiver == receiver) & s.donor.str.startswith("spec_")].copy()
    q["kind"] = np.where(q.donor.map(donor_factor) == q.factor, "on-target", "off-target")
    pp = p[p.model.str.startswith("spec_")].copy()
    pp["kind"] = np.where(pp.model.map(donor_factor) == pp.factor, "on-target", "off-target")
    table = q.groupby(["kind", "stage", "map"]).norm.mean().unstack("map")[MAP_ORDER]
    table["probe"] = pp.groupby(["kind", "stage"]).norm.mean()
    table = table.reindex(STAGES, level="stage")
    return table


def depth_plot(table, receiver="multi_s0"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, kind in zip(axes, ["on-target", "off-target"]):
        t = table.loc[kind]
        x = range(len(STAGES))
        ax.plot(x, t["probe"], "k--", lw=2, label="probe (contained)")
        for m, c in zip(MAP_ORDER, ["C0", "C1", "C2", "0.6", "0.8"]):
            ax.plot(x, t[m], "-o", color=c, label=m)
        ax.set_xticks(list(x), STAGES)
        ax.set_title(f"{kind} factors of specialist donors → {receiver}")
        ax.axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("normalised accuracy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"depth_{receiver}.png", dpi=130)
    plt.close(fig)


def main():
    s, p = load()
    pd.set_option("display.width", 200, "display.precision", 3)
    print("== Test accuracy of receivers without stitching: see test_accuracy.json")
    print("\n== Self-stitch (donor == receiver) mean norm accuracy by map and stage")
    print(s[s.donor == s.receiver].groupby(["stage", "map"]).norm.mean().unstack()[MAP_ORDER])
    for receiver in ("multi_s0", "multi_s1"):
        if receiver not in set(s.receiver):
            continue
        print(f"\n== Receiver {receiver}: specialist donors, on- vs off-target")
        table = off_target_summary(s, p, receiver)
        print(table)
        heatmaps(s, p, receiver)
        depth_plot(table, receiver)
    print("\n== Seed controls (same task, other seed) into specialist receivers, mean norm")
    for a, b in [("spec_shape_s1", "spec_shape_s0"), ("spec_wall_hue_s1", "spec_wall_hue_s0"),
                 ("multi_s1", "multi_s0")]:
        q = s[(s.donor == a) & (s.receiver == b)]
        print(a, "->", b)
        print(q.groupby(["stage", "map"]).norm.mean().unstack()[MAP_ORDER])


if __name__ == "__main__":
    main()
