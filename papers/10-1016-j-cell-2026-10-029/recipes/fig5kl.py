# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "rdata>=0.11",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
#   "zstandard>=0.22",
#   "lz4>=4.3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 5K-L: Zone 1 and Zone 4 spatially constrained ligand-receptor interaction networks."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _lr_core import (
    CELL_COLORS,
    CELL_TYPES,
    DISPLAY_NAMES,
    run_spatial_lr_pipeline,
)

# Exact clockwise hexagon angles matching published Figure 5K-L
NODE_ANGLES_DEG = {
    "MSN": 0.0,
    "Astrocyte": 65.0,
    "Microglia": 125.0,
    "OPC": 180.0,
    "Oligo": 240.0,
    "Vascular": 300.0,
}


def node_radius(outgoing: float, max_ref: float = 550.0) -> float:
    """Data-coordinate circle radius scaling cleanly across 10..550 outgoing signals."""
    return 0.115 + 0.365 * (max(outgoing, 0.0) / max_ref)


def edge_lw(count: float) -> float:
    """Edge line width matching the 1 / 100 / 200 / 300 interaction legend."""
    if count <= 0:
        return 0.0
    return 0.45 + 0.40 * math.sqrt(float(count))


def draw_network(ax: plt.Axes, mat: np.ndarray, title: str) -> None:
    """Draw a 6-node directed circular interaction network with curved edges and self-loops."""
    ring_r = 1.02
    pos: dict[str, tuple[float, float]] = {}
    radii: dict[str, float] = {}
    outgoing_totals = mat.sum(axis=1)

    for i, ct in enumerate(CELL_TYPES):
        ang = math.radians(NODE_ANGLES_DEG[ct])
        pos[ct] = (ring_r * math.cos(ang), ring_r * math.sin(ang))
        radii[ct] = node_radius(float(outgoing_totals[i]))

    # 1. Draw directed edges (sender -> receiver)
    for i, s_ct in enumerate(CELL_TYPES):
        for j, r_ct in enumerate(CELL_TYPES):
            cnt = int(mat[i, j])
            if cnt <= 0:
                continue
            lw = edge_lw(cnt)
            col = CELL_COLORS[s_ct]
            if i == j:
                # Outward teardrop self-loop
                ang = math.radians(NODE_ANGLES_DEG[s_ct])
                cx, cy = pos[s_ct]
                rad_n = radii[s_ct]
                # Point self-loop outward away from node text label (matching published Figure 5K-L)
                loop_angles_deg = {
                    "MSN": 22.0,
                    "Astrocyte": 28.0,
                    "Microglia": 150.0,
                    "OPC": 222.0,
                    "Oligo": 182.0,
                    "Vascular": 325.0,
                }
                a_dir = math.radians(loop_angles_deg.get(s_ct, NODE_ANGLES_DEG[s_ct]))
                a1 = a_dir + math.radians(20)
                a2 = a_dir - math.radians(20)
                p0 = (cx + rad_n * math.cos(a1), cy + rad_n * math.sin(a1))
                p3 = (cx + (rad_n + 0.015) * math.cos(a2), cy + (rad_n + 0.015) * math.sin(a2))
                ext = rad_n + 0.44
                p1 = (cx + ext * math.cos(a_dir + math.radians(32)), cy + ext * math.sin(a_dir + math.radians(32)))
                p2 = (cx + ext * math.cos(a_dir - math.radians(32)), cy + ext * math.sin(a_dir - math.radians(32)))
                bezier = MplPath([p0, p1, p2, p3], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
                patch = FancyArrowPatch(
                    path=bezier,
                    arrowstyle=f"-|>,head_length={3.2 + 0.45 * lw:.1f},head_width={2.0 + 0.28 * lw:.1f}",
                    color=col,
                    alpha=0.72,
                    linewidth=lw,
                    zorder=2,
                )
                ax.add_patch(patch)
            else:
                x1, y1 = pos[s_ct]
                x2, y2 = pos[r_ct]
                dx, dy = x2 - x1, y2 - y1
                dist = math.hypot(dx, dy)
                if dist <= 1e-6:
                    continue
                ux, uy = dx / dist, dy / dist
                # Start/end on node perimeters with slight lateral offset for reciprocal pairs
                has_rev = int(mat[j, i]) > 0
                curv = 0.22 if has_rev else 0.14
                # Shift start/end slightly outward along normal so reciprocal arrowheads don't overlap
                nx_v, ny_v = -uy, ux
                off = 0.04 if has_rev else 0.0
                sx = x1 + ux * radii[s_ct] + nx_v * off
                sy = y1 + uy * radii[s_ct] + ny_v * off
                ex = x2 - ux * (radii[r_ct] + 0.015) + nx_v * off
                ey = y2 - uy * (radii[r_ct] + 0.015) + ny_v * off
                arrow = FancyArrowPatch(
                    (sx, sy),
                    (ex, ey),
                    connectionstyle=f"arc3,rad={curv}",
                    arrowstyle=f"-|>,head_length={3.5 + 0.45 * lw:.1f},head_width={2.1 + 0.28 * lw:.1f}",
                    color=col,
                    alpha=0.72,
                    linewidth=lw,
                    zorder=2,
                )
                ax.add_patch(arrow)

    # 2. Draw nodes on top of edges
    for i, ct in enumerate(CELL_TYPES):
        cx, cy = pos[ct]
        rad_n = radii[ct]
        circ = Circle(
            (cx, cy),
            radius=rad_n,
            facecolor=CELL_COLORS[ct],
            edgecolor="#333333",
            linewidth=0.75,
            zorder=4,
        )
        ax.add_patch(circ)

    # 3. Clean non-overlapping node labels (kept clear of self-loops)
    label_offsets = {
        "MSN": (0.06, radii["MSN"] + 0.14, "center", "bottom"),
        "Astrocyte": (-0.06, radii["Astrocyte"] + 0.10, "center", "bottom"),
        "Microglia": (-0.16, radii["Microglia"] + 0.09, "center", "bottom"),
        "OPC": (-0.10, radii["OPC"] + 0.10, "center", "bottom"),
        "Oligo": (0.04, -radii["Oligo"] - 0.10, "center", "top"),
        "Vascular": (0.04, -radii["Vascular"] - 0.10, "center", "top"),
    }
    for ct in CELL_TYPES:
        cx, cy = pos[ct]
        ox, oy, ha, va = label_offsets[ct]
        ax.text(cx + ox, cy + oy, DISPLAY_NAMES[ct], fontsize=11, ha=ha, va=va, color="#111111", zorder=6)

    ax.set_title(title, fontsize=12.5, pad=8)
    ax.set_xlim(-1.82, 2.02)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig5kl")

    validated, stats_df, _ = run_spatial_lr_pipeline(
        data_dir, radius_um=200.0, trim=0.10, n_shuffles=200, shuffle_seed=42, include_wm=True
    )

    z1_df = validated[validated["Mean_Delta"] > 0.0]
    z4_df = validated[validated["Mean_Delta"] < 0.0]

    def build_count_mat(sub_df) -> np.ndarray:
        m = np.zeros((len(CELL_TYPES), len(CELL_TYPES)), dtype=int)
        c2i = {c: i for i, c in enumerate(CELL_TYPES)}
        for _, r in sub_df.iterrows():
            m[c2i[r["Sender"]], c2i[r["Receiver"]]] += 1
        return m

    m1 = build_count_mat(z1_df)
    m4 = build_count_mat(z4_df)

    # Render Figure 5K-L
    fig = plt.figure(figsize=(11.2, 6.4), dpi=220, facecolor="white")
    ax_k = fig.add_axes([0.02, 0.22, 0.47, 0.70])
    ax_l = fig.add_axes([0.50, 0.22, 0.48, 0.70])
    draw_network(ax_k, m1, "Zone 1 Interaction Network")
    draw_network(ax_l, m4, "Zone 4 Interaction Network")

    fig.text(0.02, 0.96, "K", fontsize=16, fontweight="bold", va="top")
    fig.text(0.51, 0.96, "L", fontsize=16, fontweight="bold", va="top")

    # Bottom-left legend: Interactions (line widths for 1, 100, 200, 300)
    ax_leg1 = fig.add_axes([0.10, 0.03, 0.36, 0.16])
    ax_leg1.set_xlim(0, 4.2)
    ax_leg1.set_ylim(0, 1.0)
    ax_leg1.axis("off")
    ax_leg1.text(2.1, 0.84, "Interactions", fontsize=11, ha="center", va="center")
    for idx_v, val in enumerate((1, 100, 200, 300)):
        x0 = 0.15 + idx_v * 1.02
        ax_leg1.plot(
            [x0, x0 + 0.82],
            [0.48, 0.48],
            color="#888888",
            linewidth=edge_lw(val),
            solid_capstyle="round",
        )
        ax_leg1.text(x0 + 0.41, 0.16, str(val), fontsize=10, ha="center", va="center")

    # Bottom-right legend: Outgoing Signals (circle sizes for 100, 300, 500)
    ax_leg2 = fig.add_axes([0.52, 0.01, 0.36, 0.22])
    ax_leg2.set_xlim(0, 3.6)
    ax_leg2.set_ylim(-0.65, 0.85)
    ax_leg2.set_aspect("equal")
    ax_leg2.axis("off")
    ax_leg2.text(1.0, 0.68, "Outgoing Signals", fontsize=11, ha="center", va="center")
    xs_leg = [0.55, 1.32, 2.40]
    for xc, val in zip(xs_leg, (100, 300, 500)):
        rad_v = node_radius(float(val))
        ax_leg2.add_patch(
            Circle((xc, 0.08), radius=rad_v, facecolor="#dddddd", edgecolor="#888888", linewidth=0.8)
        )
        ax_leg2.text(xc, -0.52, str(val), fontsize=10, ha="center", va="center")

    fig.savefig(out_dir / "fig5kl.png", dpi=220, facecolor="white")
    plt.close(fig)

    z1_out = {DISPLAY_NAMES[ct]: int(m1[i].sum()) for i, ct in enumerate(CELL_TYPES)}
    z4_out = {DISPLAY_NAMES[ct]: int(m4[i].sum()) for i, ct in enumerate(CELL_TYPES)}
    # Check custom TGFB2_TGFBR3 sign split
    tgf_aa = validated[(validated["Interaction"] == "TGFB2_TGFBR3") & (validated["Sender"] == "Astrocyte") & (validated["Receiver"] == "Astrocyte")]
    tgf_am = validated[(validated["Interaction"] == "TGFB2_TGFBR3") & (validated["Sender"] == "Astrocyte") & (validated["Receiver"] == "MSN")]
    metrics = {
        "n_total_robust_lr": int(len(validated)),
        "n_zone1_robust_lr": int(len(z1_df)),
        "n_zone4_robust_lr": int(len(z4_df)),
        "n_tested_family": int(stats_df["P_Value"].notna().sum()),
        "zone1_outgoing_by_type": z1_out,
        "zone4_outgoing_by_type": z4_out,
        "z4_spn_outgoing_exceeds_z1": bool(z4_out["SPN"] > z1_out["SPN"]),
        "spn_top_sender_both_zones": bool(
            z1_out["SPN"] == max(z1_out.values()) and z4_out["SPN"] == max(z4_out.values())
        ),
        "z1_msn_to_astro": int(m1[0, 1]),
        "z4_msn_to_astro": int(m4[0, 1]),
        "z1_astro_to_msn": int(m1[1, 0]),
        "z4_astro_to_msn": int(m4[1, 0]),
        "tgfb2_tgfbr3_astro_astro_z1_positive": bool(len(tgf_aa) > 0 and float(tgf_aa["Mean_Delta"].iloc[0]) > 0.0),
        "tgfb2_tgfbr3_astro_msn_z4_negative": bool(len(tgf_am) > 0 and float(tgf_am["Mean_Delta"].iloc[0]) < 0.0),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
