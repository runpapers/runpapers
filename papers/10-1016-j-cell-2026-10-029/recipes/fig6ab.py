# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "harmonypy>=0.0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26,<2.2",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "umap-learn>=0.5.6",
# ]
# ///
"""Reproduce Figure 6A-B: mouse Slide-tags striatal atlas composition and D1 matrix SPN zones."""

from __future__ import annotations

import gc
import gzip
import json
import os
from pathlib import Path

import anndata as ad
import harmonypy as hm
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, gaussian_filter
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import umap

ZONE_ORDER = ["mA", "mB", "mC", "mD"]
ZONE_COLORS = {
    "mA": "#2ca02c",
    "mB": "#ff7f0e",
    "mC": "#1f77b4",
    "mD": "#d62728",
}
CLASS_ORDER = ["Ex", "In", "Astro", "Oligo", "OPC", "Imm", "Vasc", "Other"]


def _read_nrrd_uint32(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    sep = raw.find(b"\n\n")
    hdr_txt = raw[:sep].decode("ascii")
    body = raw[sep + 2 :]
    hdr: dict[str, str] = {}
    for line in hdr_txt.splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            hdr[k.strip()] = v.strip()
    if hdr.get("encoding") == "gzip":
        body = gzip.decompress(body)
    dt = np.dtype("<u4" if hdr.get("endian", "little") == "little" else ">u4")
    sizes = [int(x) for x in hdr["sizes"].split()]
    return np.frombuffer(body, dtype=dt).reshape(sizes, order="F")


def _map_wmb_class(cls_s: pd.Series, sub_s: pd.Series) -> np.ndarray:
    c = cls_s.astype(str)
    sc = sub_s.astype(str)
    return np.where(
        c == "30 Astro-Epen",
        "Astro",
        np.where(
            (c == "31 OPC-Oligo") & sc.str.contains("326 OPC", regex=False),
            "OPC",
            np.where(
                c == "31 OPC-Oligo",
                "Oligo",
                np.where(
                    c == "34 Immune",
                    "Imm",
                    np.where(
                        c == "33 Vascular",
                        "Vasc",
                        np.where(
                            c == "32 OEC",
                            "Other",
                            np.where(
                                c.str.contains("Glut", regex=False),
                                "Ex",
                                np.where(c.str.contains("GABA", regex=False), "In", "Other"),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def _compute_harmony_umap(zd: ad.AnnData) -> tuple[np.ndarray, float]:
    X_raw = zd.X.tocsr()
    n_cells, n_genes = X_raw.shape

    # 1. Seurat v3 vst HVG selection (top 2,000 genes) without duplicating full sparse matrix
    mu = np.asarray(X_raw.mean(axis=0), dtype=np.float64).ravel()
    sum_sq = np.bincount(X_raw.indices, weights=X_raw.data.astype(np.float64) ** 2, minlength=n_genes)
    var = (sum_sq / n_cells - mu ** 2) * (n_cells / max(n_cells - 1, 1))
    pos = (mu > 0) & (var > 0)
    log_mu = np.log10(mu[pos])
    log_var = np.log10(var[pos])

    order = np.argsort(log_mu)
    xs, ys = log_mu[order], log_var[order]
    edges = np.linspace(xs[0], xs[-1], 31)
    bx, by = [], []
    for i in range(30):
        m = (xs >= edges[i]) & (xs <= edges[i + 1])
        if m.sum() >= 5:
            bx.append(float(np.median(xs[m])))
            by.append(float(np.median(ys[m])))
    exp_sd = np.sqrt(10.0 ** np.interp(log_mu, bx, by))

    # Vectorized clipped standardized variance on CSR non-zeros (no CSC copy needed!)
    clip_max = float(np.sqrt(n_cells))
    pos_idx = np.where(pos)[0]
    pos_rank = np.full(n_genes, -1, dtype=np.int32)
    pos_rank[pos_idx] = np.arange(len(pos_idx), dtype=np.int32)
    mu_p = mu[pos_idx]
    z0 = np.clip((0.0 - mu_p) / exp_sd, -clip_max, clip_max)
    col_r = pos_rank[X_raw.indices]
    valid = col_r >= 0
    vr = col_r[valid]
    znz = np.clip((X_raw.data[valid].astype(np.float64) - mu_p[vr]) / exp_sd[vr], -clip_max, clip_max)
    nnz_per_col = np.bincount(vr, minlength=len(pos_idx))
    n0 = n_cells - nnz_per_col
    s1 = n0 * z0 + np.bincount(vr, weights=znz, minlength=len(pos_idx))
    s2 = n0 * (z0 * z0) + np.bincount(vr, weights=znz * znz, minlength=len(pos_idx))
    std_var = (s2 - (s1 * s1) / n_cells) / (n_cells - 1)
    del col_r, valid, vr, znz

    hvg_idx = pos_idx[np.argsort(-std_var)[:2000]]

    # 2. Log1p(CP10k) and per-mouse z-scoring (clip +-10)
    tot = np.asarray(X_raw.sum(axis=1), dtype=np.float64).ravel()
    X_hvg = np.log1p(X_raw[:, hvg_idx].toarray().astype(np.float32) / np.maximum(tot[:, None], 1.0).astype(np.float32) * 1e4)
    del X_raw
    mice = zd.obs["mouse"].astype(str).to_numpy()
    X_scaled = np.zeros_like(X_hvg, dtype=np.float32)
    for ms in np.unique(mice):
        m = mice == ms
        sub = X_hvg[m]
        mu_m = sub.mean(axis=0, keepdims=True)
        sd_m = sub.std(axis=0, ddof=1, keepdims=True)
        sd_m[sd_m < 1e-8] = 1.0
        X_scaled[m] = np.clip((sub - mu_m) / sd_m, -10.0, 10.0)
    del X_hvg

    # 3. 30-PC PCA (scores U*S already weighted by singular values) + Harmony on mouse
    pcs = PCA(n_components=30, svd_solver="randomized", random_state=42).fit_transform(X_scaled)
    del X_scaled
    gc.collect()
    meta = pd.DataFrame({"mouse": mice})
    ho = hm.run_harmony(pcs, meta, "mouse", random_state=42, verbose=False)
    Z = ho.Z_corr.T if ho.Z_corr.shape[0] == 30 else ho.Z_corr

    zones = zd.obs["zone"].astype(str).to_numpy()
    nbrs = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    purity = float(np.mean(zones[nbrs] == zones[:, None]))

    # 4. UMAP + deterministic orientation (mC left, mA right, mB upper, mD lower)
    emb = umap.UMAP(
        n_neighbors=30,
        min_dist=0.3,
        metric="cosine",
        random_state=42,
    ).fit_transform(Z)
    c_mc = emb[zones == "mC"].mean(axis=0)
    c_ma = emb[zones == "mA"].mean(axis=0)
    v = c_ma - c_mc
    ang = np.arctan2(v[1], v[0])
    rot = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    emb = (emb - emb.mean(axis=0)) @ rot.T
    if emb[zones == "mB", 1].mean() < emb[zones == "mD", 1].mean():
        emb[:, 1] = -emb[:, 1]
    return emb, purity


def _make_ccf_template_slice(ann_slice: np.ndarray) -> np.ndarray:
    """Create a soft anatomical template image from a 2D CCFv3 annotation slice."""
    brain = (ann_slice > 0).astype(np.float32)
    # Highlight outer pial boundary and major region transitions subtly
    edges = np.zeros_like(brain)
    edges[:-1, :] = np.maximum(edges[:-1, :], (ann_slice[:-1, :] != ann_slice[1:, :]).astype(np.float32))
    edges[:, :-1] = np.maximum(edges[:, :-1], (ann_slice[:, :-1] != ann_slice[:, 1:]).astype(np.float32))
    rim = brain - binary_erosion(brain > 0, iterations=3).astype(np.float32)
    # Soft white-to-warm-grey shading inside brain, pure white outside
    bg = np.ones((ann_slice.shape[0], ann_slice.shape[1], 3), dtype=np.float32)
    interior = gaussian_filter(0.955 - 0.08 * edges - 0.10 * rim, sigma=1.4)
    interior = np.clip(interior, 0.72, 0.96)
    mask = brain > 0
    for ch, tint in enumerate((1.0, 0.995, 0.985)):
        plane = bg[:, :, ch]
        plane[mask] = interior[mask] * tint
    return bg


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    })

    # 1. Load mouse ALL metadata for Figure 6A counts & Figure 6B native background
    m_all = pd.read_csv(
        data_dir / "mouse_striatum_atlas_cell_metadata_ALL_2026-08-22.csv.gz",
        usecols=[
            "mouse", "plane", "section", "hemisphere", "class", "subclass",
            "high_quality", "has_spatial", "x_um", "y_um",
            "has_ccf", "ccf_ap_um", "ccf_dv_um", "ccf_ml_um", "zone",
        ],
        low_memory=False,
    )
    n_total = int(len(m_all))
    n_spatial = int(m_all["has_spatial"].astype(bool).sum())
    n_mice = int(m_all["mouse"].nunique())
    sec_by_plane = m_all.groupby("plane")["section"].nunique().to_dict()
    n_coronal = int(sec_by_plane.get("coronal", 0))
    n_sagittal = int(sec_by_plane.get("sagittal", 0))

    hq_sp = m_all[m_all["high_quality"].astype(bool) & m_all["has_spatial"].astype(bool)]
    bar_cls = _map_wmb_class(hq_sp["class"], hq_sp["subclass"])
    bar_counts = {k: int((bar_cls == k).sum()) for k in CLASS_ORDER}
    n_hq_sp = int(len(hq_sp))
    c1_sp = m_all[(m_all["section"] == "C1_19") & (m_all["has_spatial"].astype(bool))][["x_um", "y_um", "zone"]].copy()
    s1_sp = m_all[(m_all["section"] == "S1_09") & (m_all["has_spatial"].astype(bool))][["x_um", "y_um", "zone"]].copy()
    del m_all, hq_sp, bar_cls
    gc.collect()

    # 2. Load mouse zonal D1 AnnData and build Harmony UMAP
    zd = ad.read_h5ad(data_dir / "mouse_striatum_atlas_zonal_D1_2026-08-22.h5ad")
    n_zonal = int(zd.n_obs)
    zd_obs = zd.obs[["mouse", "has_ccf", "ccf_ap_um", "ccf_dv_um", "ccf_ml_um", "zone"]].copy()
    zone_counts = {z: int((zd_obs["zone"].astype(str) == z).sum()) for z in ZONE_ORDER}
    umap_xy, purity_15nn = _compute_harmony_umap(zd)
    del zd
    gc.collect()
    zd_zones = zd_obs["zone"].astype(str).to_numpy()

    # 3. Load CCFv3 25-um annotation volume for Figure 6B bottom anatomical templates & CP|ACB mask
    ann25 = _read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    zd_ccf = zd_obs[zd_obs["has_ccf"].astype(bool) & zd_obs["ccf_ap_um"].notna()].copy()
    zd_ccf["ml_R"] = np.where(zd_ccf["ccf_ml_um"] < 5700.0, 11400.0 - zd_ccf["ccf_ml_um"], zd_ccf["ccf_ml_um"])
    ap_i = np.clip((zd_ccf["ccf_ap_um"].to_numpy() / 25.0).astype(int), 0, ann25.shape[0] - 1)
    dv_i = np.clip((zd_ccf["ccf_dv_um"].to_numpy() / 25.0).astype(int), 0, ann25.shape[1] - 1)
    ml_i = np.clip((zd_ccf["ml_R"].to_numpy() / 25.0).astype(int), 0, ann25.shape[2] - 1)
    zd_ccf = zd_ccf[np.isin(ann25[ap_i, dv_i, ml_i], [672, 56])].copy()

    # 4. Build Figure 6A-B composite matching published proportions
    fig = plt.figure(figsize=(11.2, 7.2), dpi=250)
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.28, 0.72], left=0.04, right=0.98, top=0.96, bottom=0.07, wspace=0.08)

    # Panel A (left column: top summary text box + bottom 8-bar log10 chart)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[0.46, 0.54], hspace=0.14)
    ax_a_top = fig.add_subplot(gs_a[0])
    ax_a_top.axis("off")
    ax_a_top.text(-0.12, 1.04, "A", transform=ax_a_top.transAxes, fontsize=14, fontweight="bold", va="top")
    ax_a_top.text(0.50, 0.86, f"{n_mice} mice\n{n_coronal + n_sagittal} sections", transform=ax_a_top.transAxes,
                  ha="center", va="top", fontsize=10.5, linespacing=1.3)
    ax_a_top.text(0.50, 0.56, f"{n_total:,} total nuclei\n{n_spatial:,} spatial nuclei", transform=ax_a_top.transAxes,
                  ha="center", va="top", fontsize=10.0, linespacing=1.35)
    ax_a_top.text(0.24, 0.16, f"{n_coronal} coronal\nsections", transform=ax_a_top.transAxes,
                  ha="center", va="top", fontsize=9.2, linespacing=1.2)
    ax_a_top.text(0.76, 0.16, f"{n_sagittal} sagittal\nsections", transform=ax_a_top.transAxes,
                  ha="center", va="top", fontsize=9.2, linespacing=1.2)

    ax_a_bar = fig.add_subplot(gs_a[1])
    xs_b = np.arange(len(CLASS_ORDER))
    ys_b = [bar_counts[k] for k in CLASS_ORDER]
    ax_a_bar.bar(xs_b, ys_b, width=0.62, color="#3b5ea8", edgecolor="#1e2d4f", linewidth=0.7)
    ax_a_bar.set_yscale("log")
    ax_a_bar.set_ylim(50, 2.2e5)
    ax_a_bar.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax_a_bar.set_yticklabels([r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"], fontsize=9.5)
    ax_a_bar.set_xticks(xs_b)
    ax_a_bar.set_xticklabels(CLASS_ORDER, rotation=90, fontsize=9.0)
    ax_a_bar.spines["top"].set_visible(False)
    ax_a_bar.spines["right"].set_visible(False)
    ax_a_bar.tick_params(axis="x", length=0, pad=3)
    ax_a_bar.minorticks_off()

    # Panel B (right column: top 3 views, middle legend strip, bottom 4 CCFv3 views)
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], height_ratios=[0.44, 0.10, 0.46], hspace=0.06)

    # Top row of B: UMAP + native coronal C1_19 + native sagittal S1_09
    gs_b_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_b[0], width_ratios=[1.05, 0.80, 1.35], wspace=0.05)

    # B1: UMAP (portrait aspect ~0.88:1 W:H matching published Figure 6B)
    ax_u = fig.add_subplot(gs_b_top[0])
    ax_u.text(-0.08, 1.06, "B", transform=ax_u.transAxes, fontsize=14, fontweight="bold", va="top")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(umap_xy))
    u_cols = np.array([ZONE_COLORS[z] for z in zd_zones])
    ux = umap_xy[:, 0]
    uy = umap_xy[:, 1]
    # Scale y slightly relative to x to match the taller ~0.88:1 W:H published UMAP silhouette
    ux_s = (ux - ux.mean()) / max(ux.std(), 1e-9)
    uy_s = (uy - uy.mean()) / max(uy.std(), 1e-9) * 1.18
    ax_u.scatter(ux_s[perm], uy_s[perm], c=u_cols[perm], s=0.9, alpha=0.85, linewidths=0, rasterized=True)
    ax_u.set_aspect("equal")
    ax_u.margins(0.08)
    ax_u.axis("off")
    # UMAP1/UMAP2 axis arrows in lower-left
    ax_u.annotate("", xy=(0.30, 0.04), xytext=(0.04, 0.04), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "black"})
    ax_u.annotate("", xy=(0.04, 0.30), xytext=(0.04, 0.04), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "black"})
    ax_u.text(0.17, 0.00, "UMAP1", transform=ax_u.transAxes, ha="center", va="top", fontsize=7.5)
    ax_u.text(0.01, 0.17, "UMAP2", transform=ax_u.transAxes, ha="right", va="center", rotation=90, fontsize=7.5)

    # B2: Native coronal slide C1_19
    ax_nc = fig.add_subplot(gs_b_top[1])
    c1_zd = c1_sp[c1_sp["zone"].notna()]
    ax_nc.scatter(c1_sp["x_um"], c1_sp["y_um"], c="#d4d4d4", s=0.7, linewidths=0, rasterized=True)
    ax_nc.scatter(c1_zd["x_um"], c1_zd["y_um"], c=c1_zd["zone"].map(ZONE_COLORS), s=7.5, linewidths=0, rasterized=True)
    ax_nc.set_aspect("equal")
    ax_nc.margins(0.04)
    ax_nc.axis("off")

    # B3: Native sagittal slide S1_09 (+ 1 mm scalebar)
    ax_ns = fig.add_subplot(gs_b_top[2])
    s1_zd = s1_sp[s1_sp["zone"].notna()]
    ax_ns.scatter(s1_sp["x_um"], s1_sp["y_um"], c="#d4d4d4", s=0.6, linewidths=0, rasterized=True)
    ax_ns.scatter(s1_zd["x_um"], s1_zd["y_um"], c=s1_zd["zone"].map(ZONE_COLORS), s=7.5, linewidths=0, rasterized=True)
    ax_ns.set_aspect("equal")
    ax_ns.margins(0.04)
    xl, xr = ax_ns.get_xlim()
    yb, yt = ax_ns.get_ylim()
    bar_x0 = xl + 0.18 * (xr - xl)
    bar_y = yb - 0.04 * (yt - yb)
    ax_ns.plot([bar_x0, bar_x0 + 1000.0], [bar_y, bar_y], color="black", lw=2.0, clip_on=False)
    ax_ns.axis("off")

    # Middle legend row
    ax_leg = fig.add_subplot(gs_b[1])
    ax_leg.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ZONE_COLORS[z],
                   markeredgecolor="none", markersize=12, label=z)
        for z in ZONE_ORDER
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=11.5,
                  handletextpad=0.35, columnspacing=1.2)

    # Bottom row of B: 2 coronal + 2 sagittal CCFv3 slabs on faint CCFv3 anatomical templates
    gs_b_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_b[2], width_ratios=[0.85, 0.85, 1.32, 1.32], wspace=0.03)
    cor_slabs = [4.45, 4.95]
    sag_slabs = [6.90, 8.45]

    for idx_c, ap_c in enumerate(cor_slabs):
        ax = fig.add_subplot(gs_b_bot[idx_c])
        ap_v = int(round(ap_c * 1000.0 / 25.0))
        tpl = _make_ccf_template_slice(ann25[ap_v, :, 228:])
        ax.imshow(tpl, origin="upper", extent=[5700.0, 11400.0, 8000.0, 0.0])
        sub = zd_ccf[(zd_ccf["ccf_ap_um"] >= (ap_c - 0.25) * 1000.0) & (zd_ccf["ccf_ap_um"] <= (ap_c + 0.25) * 1000.0)]
        p = rng.permutation(len(sub))
        ax.scatter(
            sub["ml_R"].to_numpy()[p],
            sub["ccf_dv_um"].to_numpy()[p],
            c=sub["zone"].map(ZONE_COLORS).to_numpy()[p],
            s=1.4,
            linewidths=0,
            rasterized=True,
        )
        ax.set_xlim(5700.0, 10850.0)
        ax.set_ylim(7850.0, 650.0)
        ax.set_aspect("equal")
        ax.axis("off")

    for idx_s, ml_c in enumerate(sag_slabs):
        ax = fig.add_subplot(gs_b_bot[2 + idx_s])
        ml_v = int(round(ml_c * 1000.0 / 25.0))
        tpl = _make_ccf_template_slice(ann25[:, :, ml_v].T)
        ax.imshow(tpl, origin="upper", extent=[0.0, 13200.0, 8000.0, 0.0])
        sub = zd_ccf[(zd_ccf["ml_R"] >= (ml_c - 0.25) * 1000.0) & (zd_ccf["ml_R"] <= (ml_c + 0.25) * 1000.0)]
        p = rng.permutation(len(sub))
        ax.scatter(
            sub["ccf_ap_um"].to_numpy()[p],
            sub["ccf_dv_um"].to_numpy()[p],
            c=sub["zone"].map(ZONE_COLORS).to_numpy()[p],
            s=1.4,
            linewidths=0,
            rasterized=True,
        )
        ax.set_xlim(1400.0, 9600.0)
        ax.set_ylim(7850.0, 650.0)
        ax.set_aspect("equal")
        if idx_s == 0:
            # Shared 1 mm scalebar centered under bottom CCFv3 row
            ax.plot([1400.0, 2400.0], [8200.0, 8200.0], color="black", lw=2.0, clip_on=False)
        ax.axis("off")

    fig.savefig(out_dir / "fig6ab.png", dpi=250)
    plt.close(fig)

    metrics = {
        "mouse_n_mice": n_mice,
        "mouse_coronal_sections": n_coronal,
        "mouse_sagittal_sections": n_sagittal,
        "mouse_total_nuclei": n_total,
        "mouse_spatial_nuclei": n_spatial,
        "mouse_hq_spatial_nuclei": n_hq_sp,
        "mouse_zonal_d1_nuclei": n_zonal,
        "mouse_n_zones": len(ZONE_ORDER),
        "class_bar_in_exceeds_ex": bool(bar_counts["In"] > bar_counts["Ex"] > 100000),
        "class_bar_other_count": int(bar_counts["Other"]),
        "harmony_15nn_zone_purity_ok": bool(purity_15nn > 0.80),
        "harmony_15nn_zone_purity": round(purity_15nn, 4),
        "class_bar_counts_hq_spatial": bar_counts,
        "zone_counts": zone_counts,
        "native_sections": {"coronal": "C1_19", "sagittal": "S1_09"},
        "ccf_slabs_mm": {"coronal_ap": cor_slabs, "sagittal_ml": sag_slabs},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
