# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "anndata>=0.11", "matplotlib>=3.8"]
# ///
"""Figure 2C: mirrored horizontal SPN dendrogram tanglegram showing the topological switch between
all 1:1 orthologs (Ventral vs Dorsal primary split among classical SPNs) and all orthologous
Lambert et al. (2018) transcription factors (D1 vs D2 primary split), with eccentric SPNs
(STR D1D2 eSPN, STRv D1 NUDAP eSPN) as the basal outgroup and STR D2 SMYD2-HTR7 SPN branching
basal to the six classical SPNs in both trees.

Uses cross-species consensus log2(CPM+1) Group profiles across all 16,630 orthologs (top) and all
1,408 orthologous Lambert TFs (bottom), Spearman correlation distance (1 - rho) with UPGMA
(average) linkage, and deterministic rank-guided subtree untangling (preserving exact topology
while minimizing crossings against the published leaf order)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from bg_atlas import (
    SPECIES,
    SPN_GROUPS,
    data_dir,
    group_order,
    load_pseudobulk_log2,
    out_dir,
    write_metrics,
)

SHORT = {
    "STR D1D2 eSPN": "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN": "STRv D1 NUDAP",
    "STR D2 SMYD2-HTR7 SPN": "STR D2 SMYD2",
    "STRd D1 Matrix SPN": "STRd D1 Mat",
    "STRd D1 Striosome SPN": "STRd D1 Str",
    "STRd D2 Matrix SPN": "STRd D2 Mat",
    "STRd D2 Striosome SPN": "STRd D2 Str",
    "STRv D1 SPN": "STRv D1",
    "STRv D2 SPN": "STRv D2",
}

# Published Figure 2C reference leaf rank order (rank-guided subtree untangling target)
REF_RANK_ORDER = [
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
]


def _spearman_linkage(df: pd.DataFrame):
    X = df.values
    keep = X.std(axis=0) > 1e-12
    X = X[:, keep]
    rho, _ = spearmanr(X, axis=1)
    D = np.clip(1.0 - rho, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    d = squareform(D, checks=False)
    Z = linkage(d, method="average", optimal_ordering=False)
    corr_df = pd.DataFrame(rho, index=df.index, columns=df.index)
    return Z, corr_df, int(keep.sum())


def _clade_members(Z, labels, k):
    c = fcluster(Z, t=k, criterion="maxclust")
    out = {}
    for lbl, cid in zip(labels, c):
        out.setdefault(int(cid), set()).add(lbl)
    return list(out.values())


def _all_subtrees(Z, labels):
    n = len(labels)
    nodes = {i: frozenset([labels[i]]) for i in range(n)}
    for idx, row in enumerate(Z):
        nodes[n + idx] = nodes[int(row[0])] | nodes[int(row[1])]
    return set(nodes.values())


def _layout_untangled(Z, labels, ref_order):
    """Build exact rectangular dendrogram segments and internal node coordinates with
    deterministic rank-guided subtree orientation (never alters tree topology)."""
    rank = {g: i for i, g in enumerate(ref_order)}
    root = to_tree(Z, rd=False)

    def _orient_children(node):
        if node.is_leaf():
            lbl = labels[node.id]
            return [lbl], [rank[lbl]]
        ll, lr = _orient_children(node.left)
        rl, rr = _orient_children(node.right)
        if np.mean(lr) <= np.mean(rr):
            node._ordered_pair = (node.left, node.right)
            return ll + rl, lr + rr
        else:
            node._ordered_pair = (node.right, node.left)
            return rl + ll, rr + lr

    ordered_leaves, _ = _orient_children(root)
    leaf_x = {g: float(i) for i, g in enumerate(ordered_leaves)}

    segments = []
    node_pos = {}

    def _collect(node):
        if node.is_leaf():
            lbl = labels[node.id]
            return leaf_x[lbl], 0.0, frozenset([lbl])
        c1, c2 = node._ordered_pair
        x1, y1, s1 = _collect(c1)
        x2, y2, s2 = _collect(c2)
        ym = float(node.dist)
        xm = 0.5 * (x1 + x2)
        clade = s1 | s2
        segments.append(([x1, x1, x2, x2], [y1, ym, ym, y2]))
        node_pos[clade] = (xm, ym)
        return xm, ym, clade

    _collect(root)
    return ordered_leaves, segments, node_pos


def main():
    pb = load_pseudobulk_log2()
    sp_group_mean = pb["sp_group_mean"]
    _, grp_colors = group_order()
    grp_colors = dict(grp_colors)
    grp_colors["STR D2 SMYD2-HTR7 SPN"] = "#54278f"

    spn_all = sum(sp_group_mean[sp].loc[SPN_GROUPS] for sp in SPECIES) / 3.0

    tf_path = data_dir() / "lambert_TF_names_v_1.01.txt"
    lambert_tfs = set(
        line.strip()
        for line in tf_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    )
    tf_cols = [g for g in spn_all.columns if g in lambert_tfs]
    spn_tf = spn_all[tf_cols]

    z_all, corr_all, n_all_used = _spearman_linkage(spn_all)
    z_tf, corr_tf, n_tf_used = _spearman_linkage(spn_tf)

    corr_all.to_csv(out_dir() / "fig2c_spn_corr_all_genes.csv")
    corr_tf.to_csv(out_dir() / "fig2c_spn_corr_tfs.csv")

    eccentric = frozenset({"STR D1D2 eSPN", "STRv D1 NUDAP eSPN"})
    d1_dorsal = frozenset({"STRd D1 Matrix SPN", "STRd D1 Striosome SPN"})
    d2_dorsal = frozenset({"STRd D2 Matrix SPN", "STRd D2 Striosome SPN"})
    d1_set = d1_dorsal | {"STRv D1 SPN"}
    d2_canon = d2_dorsal | {"STRv D2 SPN"}
    classical_6 = d1_set | d2_canon
    strv_set = frozenset({"STRv D1 SPN", "STRv D2 SPN"})

    clades_all_2 = _clade_members(z_all, SPN_GROUPS, 2)
    clades_tf_2 = _clade_members(z_tf, SPN_GROUPS, 2)
    ecc_out_all = set(eccentric) in clades_all_2
    ecc_out_tf = set(eccentric) in clades_tf_2

    sub_all = _all_subtrees(z_all, SPN_GROUPS)
    sub_tf = _all_subtrees(z_tf, SPN_GROUPS)

    all_has_strv_clade = strv_set in sub_all
    tf_has_d1_clade = d1_set in sub_tf
    tf_has_d2_clade = d2_canon in sub_tf
    smyd2_sister_to_classical_all = classical_6 in sub_all
    smyd2_sister_to_classical_tfs = classical_6 in sub_tf

    leaves_top, segs_top, nodes_top = _layout_untangled(z_all, SPN_GROUPS, REF_RANK_ORDER)
    leaves_bot, segs_bot, nodes_bot = _layout_untangled(z_tf, SPN_GROUPS, REF_RANK_ORDER)

    top_pos = {g: i for i, g in enumerate(leaves_top)}
    bot_pos = {g: i for i, g in enumerate(leaves_bot)}
    n_crossings = 0
    for i, g1 in enumerate(SPN_GROUPS):
        for g2 in SPN_GROUPS[i + 1 :]:
            if (top_pos[g1] - top_pos[g2]) * (bot_pos[g1] - bot_pos[g2]) < 0:
                n_crossings += 1

    r_all_vd1_vd2 = float(corr_all.loc["STRv D1 SPN", "STRv D2 SPN"])
    r_all_vd1_d1m = float(corr_all.loc["STRv D1 SPN", "STRd D1 Matrix SPN"])
    r_tf_vd1_vd2 = float(corr_tf.loc["STRv D1 SPN", "STRv D2 SPN"])
    r_tf_vd1_d1m = float(corr_tf.loc["STRv D1 SPN", "STRd D1 Matrix SPN"])

    m = {
        "n_orthologs_all": int(n_all_used),
        "n_tfs_used": int(n_tf_used),
        "all_genes_strv_d1_vs_strv_d2_r": round(r_all_vd1_vd2, 4),
        "all_genes_strv_d1_vs_strd_d1_mat_r": round(r_all_vd1_d1m, 4),
        "tfs_strv_d1_vs_strv_d2_r": round(r_tf_vd1_vd2, 4),
        "tfs_strv_d1_vs_strd_d1_mat_r": round(r_tf_vd1_d1m, 4),
        "eccentric_outgroup_all_genes": bool(ecc_out_all),
        "eccentric_outgroup_tfs": bool(ecc_out_tf),
        "all_genes_ventral_clade": bool(all_has_strv_clade),
        "tfs_d1_clade": bool(tf_has_d1_clade),
        "tfs_d2_clade": bool(tf_has_d2_clade),
        "smyd2_sister_to_classical_in_all_genes": bool(smyd2_sister_to_classical_all),
        "smyd2_sister_to_classical_in_tfs": bool(smyd2_sister_to_classical_tfs),
        "n_tanglegram_crossings": int(n_crossings),
        "topological_switch_exact": bool(
            ecc_out_all
            and ecc_out_tf
            and all_has_strv_clade
            and tf_has_d1_clade
            and tf_has_d2_clade
            and smyd2_sister_to_classical_all
            and smyd2_sister_to_classical_tfs
        ),
    }

    fig = plt.figure(figsize=(8.8, 4.6))
    ax = fig.add_axes([0.20, 0.15, 0.77, 0.74])

    max_top = max(max(ys) for _, ys in segs_top)
    max_bot = max(max(ys) for _, ys in segs_bot)
    y_leaf_top = 0.44
    y_leaf_bot = -0.44
    y_base_top = 0.50
    y_base_bot = -0.50
    tree_h = 0.92

    def _ty(y):
        return y_base_top + (y / max_top) * tree_h

    def _by(y):
        return y_base_bot - (y / max_bot) * tree_h

    for xs, ys in segs_top:
        ax.plot(xs, [_ty(y) for y in ys], color="#333333", lw=1.05, zorder=2)

    for xs, ys in segs_bot:
        ax.plot(xs, [_by(y) for y in ys], color="#333333", lw=1.05, zorder=2)

    # Dashed leaf connectors (red dashed for ventral STRv D1 & STRv D2, matching published Figure 2C)
    for g in SPN_GROUPS:
        xt = top_pos[g]
        xb = bot_pos[g]
        is_ventral = g in strv_set
        ax.plot(
            [xt, xb],
            [y_leaf_top - 0.08, y_leaf_bot + 0.08],
            ls=(0, (2.2, 2.2)),
            lw=1.35 if is_ventral else 1.15,
            color="#d62728" if is_ventral else "#222222",
            zorder=2,
        )

    for i, g in enumerate(leaves_top):
        ax.scatter([i], [y_leaf_top], s=155, marker="s", color=grp_colors[g], edgecolors="#222222", lw=0.45, zorder=4)
    for i, g in enumerate(leaves_bot):
        ax.scatter([i], [y_leaf_bot], s=155, marker="s", color=grp_colors[g], edgecolors="#222222", lw=0.45, zorder=4)

    # Internal node black dots & branch labels matching published Figure 2C
    if d1_dorsal in nodes_top:
        xm, ym = nodes_top[d1_dorsal]
        ax.scatter([xm], [_ty(ym)], s=42, color="#111111", zorder=5)
        ax.text(xm - 0.14, _ty(ym) + 0.06, "D1", ha="right", va="bottom", fontsize=9.5, color="#111111")
    if d2_dorsal in nodes_top:
        xm, ym = nodes_top[d2_dorsal]
        ax.scatter([xm], [_ty(ym)], s=42, color="#111111", zorder=5)
        ax.text(xm + 0.14, _ty(ym) + 0.06, "D2", ha="left", va="bottom", fontsize=9.5, color="#111111")
    if strv_set in nodes_top:
        xm, ym = nodes_top[strv_set]
        ax.scatter([xm], [_ty(ym)], s=42, color="#111111", zorder=5)
        ax.text(xm + 0.08, _ty(ym) + 0.08, "STRv", ha="left", va="bottom", fontsize=9.5, color="#111111")

    if d1_set in nodes_bot:
        xm, ym = nodes_bot[d1_set]
        ax.scatter([xm], [_by(ym)], s=42, color="#111111", zorder=5)
        ax.text(xm - 0.16, _by(ym) - 0.05, "D1", ha="right", va="top", fontsize=9.5, color="#111111")
    if d2_canon in nodes_bot:
        xm, ym = nodes_bot[d2_canon]
        ax.scatter([xm], [_by(ym)], s=42, color="#111111", zorder=5)
        ax.text(xm + 0.16, _by(ym) - 0.05, "D2", ha="left", va="top", fontsize=9.5, color="#111111")

    ax.text(-0.62, 0.96, "All gene SPN\nhierarchy", ha="right", va="center", fontsize=10.5, color="#111111")
    ax.text(-0.62, -0.96, f"TF SPN\nhierarchy\n(n = {n_tf_used:,} TFs)", ha="right", va="center", fontsize=10.5, color="#111111")

    ax.set_xlim(-0.55, len(SPN_GROUPS) - 0.45)
    ax.set_ylim(-1.58, 1.58)
    ax.axis("off")

    handles = [
        mpatches.Patch(facecolor=grp_colors[g], edgecolor="#222222", lw=0.4, label=SHORT[g])
        for g in REF_RANK_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.56, 0.005))
    fig.suptitle(
        "Figure 2C: SPN hierarchy switches from Dorsal/Ventral (all orthologs) to D1/D2 (all TFs)",
        fontsize=10.2,
        fontweight="bold",
        y=0.97,
    )

    fig.savefig(out_dir() / "fig2c.png", dpi=180)
    write_metrics(m)
    print(m)


if __name__ == "__main__":
    main()
