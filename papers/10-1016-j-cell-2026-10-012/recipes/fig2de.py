# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "anndata>=0.11", "h5py>=3.10", "scikit-learn>=1.5", "umap-learn>=0.5.6", "scvi-tools>=1.0", "torch>=2.0", "matplotlib>=3.8"]
# ///
"""Figure 2D-E: cross-species integrated SPN 2D projection across all 9 spiny projection neuron (SPN)
Groups (841,005 nuclei) alongside the 30-gene stacked violin marker plot and top Expressolog
conservation bar.

Panel 2D follows the authors' xspecies/HMBA_subset_UMAPs.py count-based scVI architecture on raw UMIs
(HMBA-10xMultiome-BG-Cross-Species-raw.h5ad): Seurat v3 VST 2,000 HVGs -> 3-layer 64D SCVI
(n_hidden=128, n_latent=64, n_layers=3, dispersion='gene-batch', batch_key='donor_label') trained on
150,000 SPNs preserving exact natural Group proportions (~1.60% STR D2 SMYD2-HTR7 SPN) -> UMAP
(n_neighbors=15, min_dist=0.5, metric='euclidean') with canonical orientation, subtle dashed subclass
domain contours, non-occluding external subclass labels, and the minimal bottom-left L-shaped
UMAP-1 / UMAP-2 corner indicator.
Panel 2E renders the exact 30 published markers across the 9 SPN Groups as stacked horizontal violins
colored by median log2(CPM+1) expression, topped by each gene's 10-Group LGE projection-neuron
Expressolog conservation AUROC ribbon (Class == 'CN LGE GABA' excluding GPe MEIS2-SOX6 GABA, i.e.,
the 9 SPN Groups plus OT ICj Granule, matching the authors' expressologs_MSNs.py)."""
import os
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi
import torch
import umap
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from bg_atlas import (
    SPECIES,
    SPN_GROUPS,
    compute_expressolog_auroc,
    data_dir,
    group_order,
    load_cells,
    out_dir,
    write_metrics,
)

# Natural-proportion SPN training sample size (preserves exact ~1.60% STR D2 SMYD2-HTR7 SPN share)
SCVI_TRAIN_CELLS = 150000
UMAP_PLOT_CELLS = 120000

# Exact 30 genes left-to-right from published Figure 2E (Cell 2026)
FIG2E_GENES = [
    "COCH", "DRD1", "TAC1", "CNTNAP4", "EBF1",
    "DRD2", "ADORA2A", "PENK",
    "KCNT2", "TRHDE", "GRIK1", "SMYD2", "PTN",
    "TACR1", "CASZ1", "NFIB", "VWC2L", "NTN1", "ISL1", "CUX2",
    "RXFP1", "EYA2", "KCNJ3", "TSHZ1",
    "SCN4B", "RASD2", "KCNIP1", "STXBP6", "GRIA4", "ARHGAP6",
]


def _read_h5_str_array(ds):
    arr = ds[:]
    if arr.dtype.kind == "S" or arr.dtype == object:
        return np.array([x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr])
    return arr.astype(str)


def _read_h5_var_symbols(f):
    if "gene_symbol" in f["var"]:
        g = f["var/gene_symbol"]
        if isinstance(g, h5py.Group) and "categories" in g and "codes" in g:
            return _read_h5_str_array(g["categories"])[g["codes"][:]]
        return _read_h5_str_array(g)
    return _read_h5_str_array(f["var/_index"])


def _read_h5_obs_index(f):
    for key in ("_index", "cell_label"):
        if key in f["obs"]:
            g = f["obs"][key]
            if isinstance(g, h5py.Group) and "categories" in g and "codes" in g:
                return _read_h5_str_array(g["categories"])[g["codes"][:]]
            return _read_h5_str_array(g)
    raise KeyError(f"Cannot locate obs index in {list(f['obs'].keys())}")


def _stream_h5_rows(path: Path, row_mask: np.ndarray, col_idx=None, chunk_size: int = 80000) -> sp.csr_matrix:
    with h5py.File(path, "r") as f:
        indptr = f["X/indptr"][:]
        n_rows = len(indptr) - 1
        shape_attr = f["X"].attrs.get("shape", None)
        n_cols = int(shape_attr[1]) if shape_attr is not None else len(_read_h5_var_symbols(f))
        data_ds = f["X/data"]
        idx_ds = f["X/indices"]
        blocks = []
        for s0 in range(0, n_rows, chunk_size):
            s1 = min(s0 + chunk_size, n_rows)
            loc_m = row_mask[s0:s1]
            if not loc_m.any():
                continue
            p0, p1 = int(indptr[s0]), int(indptr[s1])
            csr = sp.csr_matrix((data_ds[p0:p1], idx_ds[p0:p1], indptr[s0 : s1 + 1] - p0), shape=(s1 - s0, n_cols))
            sub = csr[loc_m]
            if col_idx is not None:
                sub = sub[:, col_idx]
            blocks.append(sub.astype(np.float32))
    return sp.vstack(blocks, format="csr")


def _loess_deg2(x: np.ndarray, y: np.ndarray, span: float = 0.3, n_knots: int = 300) -> np.ndarray:
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(xs)
    k = max(5, int(np.ceil(span * n)))
    knots = np.unique(np.quantile(xs, np.linspace(0.0, 1.0, n_knots)))
    yk = np.empty(len(knots), dtype=np.float64)
    for ki, x0 in enumerate(knots):
        d = np.abs(xs - x0)
        idx = np.argpartition(d, min(k, n - 1))[:k]
        dk = d[idx]
        h = dk.max()
        if h <= 0:
            yk[ki] = ys[idx].mean()
            continue
        u = dk / (h * 1.0001)
        w = (1.0 - u ** 3) ** 3
        dx = xs[idx] - x0
        X = np.column_stack([np.ones_like(dx), dx, dx ** 2])
        XtW = X.T * w
        beta = np.linalg.lstsq(XtW @ X + np.diag([1e-12, 1e-12, 1e-12]), XtW @ ys[idx], rcond=None)[0]
        yk[ki] = beta[0]
    return interp1d(knots, yk, kind="linear", fill_value="extrapolate")(x)


def _seurat_v3_hvg_streaming(path: Path, row_mask: np.ndarray, n_top_genes: int = 2000, chunk_size: int = 80000) -> np.ndarray:
    """Exact Seurat v3 VST HVG selection streamed in 2 passes over raw UMI CSR HDF5."""
    with h5py.File(path, "r") as f:
        indptr = f["X/indptr"][:]
        n_rows = len(indptr) - 1
        shape_attr = f["X"].attrs.get("shape", None)
        G = int(shape_attr[1]) if shape_attr is not None else len(_read_h5_var_symbols(f))
        data_ds = f["X/data"]
        idx_ds = f["X/indices"]

        N = int(row_mask.sum())
        sum1 = np.zeros(G, dtype=np.float64)
        sum2 = np.zeros(G, dtype=np.float64)
        nnz_g = np.zeros(G, dtype=np.int64)
        for s0 in range(0, n_rows, chunk_size):
            s1 = min(s0 + chunk_size, n_rows)
            loc_m = row_mask[s0:s1]
            if not loc_m.any():
                continue
            p0, p1 = int(indptr[s0]), int(indptr[s1])
            csr = sp.csr_matrix((data_ds[p0:p1], idx_ds[p0:p1], indptr[s0 : s1 + 1] - p0), shape=(s1 - s0, G))[loc_m]
            d64 = csr.data.astype(np.float64)
            sum1 += np.bincount(csr.indices, weights=d64, minlength=G)
            sum2 += np.bincount(csr.indices, weights=d64 ** 2, minlength=G)
            nnz_g += np.bincount(csr.indices, minlength=G)

        means = sum1 / max(N, 1)
        variances = np.maximum((sum2 - N * (means ** 2)) / max(N - 1, 1), 0.0)
        not_const = variances > 0
        y_fit = _loess_deg2(np.log10(means[not_const]), np.log10(variances[not_const]), span=0.3)
        est_std = np.zeros(G, dtype=np.float64)
        est_std[not_const] = np.sqrt(10.0 ** y_fit)
        reg_std = np.where(est_std > 0, est_std, 1.0)
        clip_hi = np.sqrt(float(N)) * reg_std + means

        ss_nz = np.zeros(G, dtype=np.float64)
        for s0 in range(0, n_rows, chunk_size):
            s1 = min(s0 + chunk_size, n_rows)
            loc_m = row_mask[s0:s1]
            if not loc_m.any():
                continue
            p0, p1 = int(indptr[s0]), int(indptr[s1])
            csr = sp.csr_matrix((data_ds[p0:p1], idx_ds[p0:p1], indptr[s0 : s1 + 1] - p0), shape=(s1 - s0, G))[loc_m]
            cols = csr.indices
            vals = np.minimum(csr.data.astype(np.float64), clip_hi[cols])
            ss_nz += np.bincount(cols, weights=((vals - means[cols]) / reg_std[cols]) ** 2, minlength=G)

        ss_z = (N - nnz_g) * ((means / reg_std) ** 2)
        var_norm = np.where(est_std > 0, (ss_nz + ss_z) / max(N - 1, 1), 0.0)
    return np.sort(np.argsort(var_norm)[-n_top_genes:])


def _stream_log2_pseudobulk_and_markers(log2_path: Path, cells: pd.DataFrame, order61: list, marker_genes: list, sample_mask: np.ndarray, chunk_size: int = 80000):
    """Stream Cross-Species-log2.h5ad once via h5py for Species x 61 Group means + Panel 2E marker distributions."""
    with h5py.File(log2_path, "r") as f:
        obs_names = _read_h5_obs_index(f)
        var_names = _read_h5_var_symbols(f)
        indptr = f["X/indptr"][:]
        n_cells = len(indptr) - 1
        n_genes = len(var_names)
        data_ds = f["X/data"]
        idx_ds = f["X/indices"]

        meta_idx = cells.set_index("cell_label").reindex(obs_names)
        sp_arr = meta_idx["species_genus"].astype(str).values
        gp_arr = meta_idx["Group"].astype(str).values

        keys = pd.Series(sp_arr) + "||" + pd.Series(gp_arr)
        sg_codes, sg_uniques = pd.factorize(keys)
        n_sg = len(sg_uniques)
        sg_sum = np.zeros((n_sg, n_genes), dtype=np.float64)
        sg_cnt = np.bincount(sg_codes, minlength=n_sg)

        g2i = {g: i for i, g in enumerate(var_names)}
        mk_idx = np.array([g2i[g] for g in marker_genes], dtype=np.int64)
        mk_blocks = []

        for s0 in range(0, n_cells, chunk_size):
            s1 = min(s0 + chunk_size, n_cells)
            p0, p1 = int(indptr[s0]), int(indptr[s1])
            csr = sp.csr_matrix((data_ds[p0:p1], idx_ds[p0:p1], indptr[s0 : s1 + 1] - p0), shape=(s1 - s0, n_genes))
            c_sub = sg_codes[s0:s1]
            m_ind = sp.csr_matrix(
                (np.ones(s1 - s0, dtype=np.float64), (c_sub, np.arange(s1 - s0))),
                shape=(n_sg, s1 - s0),
            )
            sg_sum += (m_ind @ csr).toarray()
            loc_m = sample_mask[s0:s1]
            if loc_m.any():
                mk_blocks.append(csr[loc_m][:, mk_idx].toarray().astype(np.float32))

    sg_meta = pd.DataFrame([u.split("||") for u in sg_uniques], columns=["Species", "Group"])
    sp_group_mean = {}
    for sp_name in SPECIES:
        g_means = pd.DataFrame(0.0, index=order61, columns=var_names, dtype=np.float64)
        sub_m = sg_meta[sg_meta["Species"] == sp_name]
        for row_i, r in sub_m.iterrows():
            grp = r["Group"]
            if grp in g_means.index and sg_cnt[row_i] > 0:
                g_means.loc[grp] = sg_sum[row_i] / sg_cnt[row_i]
        sp_group_mean[sp_name] = g_means
    X_mk = np.vstack(mk_blocks)
    return var_names, sp_group_mean, X_mk


def _knn_gpu(X_np: np.ndarray, k: int = 16, max_eval: int = 50000, seed: int = 0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(X_np)
    if n > max_eval:
        ev = np.sort(np.random.default_rng(seed).choice(n, size=max_eval, replace=False))
    else:
        ev = np.arange(n)
    Xt = torch.as_tensor(X_np[ev], dtype=torch.float32, device=device)
    nbr = np.empty((len(ev), k), dtype=np.int32)
    for b0 in range(0, len(ev), 4096):
        b1 = min(b0 + 4096, len(ev))
        d = torch.cdist(Xt[b0:b1], Xt)
        _, idx = torch.topk(d, k=k, dim=1, largest=False, sorted=True)
        nbr[b0:b1] = idx.cpu().numpy().astype(np.int32)
    return ev, nbr


def _draw_subclass_contours(ax, coords, sub_arr, grp_arr, xlim, ylim):
    """Draw subtle, non-overlapping dashed KDE domain contours around the 3 SPN subclasses
    and return each contour's (xmin, xmax, ymin, ymax) bounding box for external labeling."""
    nn = NearestNeighbors(n_neighbors=16, n_jobs=-1).fit(coords)
    _, nbr = nn.kneighbors(coords)
    _, sub_codes = np.unique(sub_arr, return_inverse=True)
    pure_mask = (sub_codes[nbr[:, 1:]] == sub_codes[:, None]).mean(axis=1) >= 0.80

    nx, ny = 220, 220
    xe = np.linspace(xlim[0], xlim[1], nx + 1)
    ye = np.linspace(ylim[0], ylim[1], ny + 1)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])

    subclasses = ["STR D1 SPN", "STR D2 SPN", "STR Eccentric SPN"]
    raw_fields = {}
    for sc_name in subclasses:
        m = (sub_arr == sc_name) & pure_mask
        H_tot, _, _ = np.histogram2d(coords[m, 0], coords[m, 1], bins=[xe, ye])
        Z = gaussian_filter(H_tot.T, sigma=5.2)
        Z = Z / (Z.max() + 1e-12)
        for g in np.unique(grp_arr[m]):
            gm = m & (grp_arr == g)
            Hg, _, _ = np.histogram2d(coords[gm, 0], coords[gm, 1], bins=[xe, ye])
            Zg = gaussian_filter(Hg.T, sigma=5.0)
            Zg = Zg / (Zg.max() + 1e-12)
            Z = np.maximum(Z, 0.35 * Zg)
        raw_fields[sc_name] = gaussian_filter(Z, sigma=1.8)

    level = 0.055
    boxes = {}
    for sc_name in subclasses:
        Z_own = raw_fields[sc_name]
        Z_other = np.maximum.reduce([raw_fields[k] for k in subclasses if k != sc_name])
        Z_clean = np.where(Z_own >= Z_other, Z_own, 0.0)
        ax.contour(xc, yc, Z_clean, levels=[level], colors="#333333", linestyles="--", linewidths=0.80, zorder=3)
        yy, xx = np.where(Z_clean >= level)
        if len(xx) > 0:
            boxes[sc_name] = (float(xc[xx].min()), float(xc[xx].max()), float(yc[yy].min()), float(yc[yy].max()))
        else:
            sm = sub_arr == sc_name
            boxes[sc_name] = (
                float(coords[sm, 0].min()),
                float(coords[sm, 0].max()),
                float(coords[sm, 1].min()),
                float(coords[sm, 1].max()),
            )
    return boxes


def main():
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    scvi.settings.seed = seed

    cells, _ = load_cells()
    order61, grp_colors = group_order()
    grp_colors = dict(grp_colors)
    grp_colors["STR D2 SMYD2-HTR7 SPN"] = "#54278f"

    raw_path = data_dir() / "HMBA-10xMultiome-BG-Cross-Species-raw.h5ad"
    log2_path = data_dir() / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad"

    with h5py.File(raw_path, "r") as f:
        obs_names = _read_h5_obs_index(f)
        var_names = _read_h5_var_symbols(f)

    meta_idx = cells.set_index("cell_label").reindex(obs_names)
    sp_arr = meta_idx["species_genus"].astype(str).values
    grp_arr = meta_idx["Group"].astype(str).values
    sub_arr = meta_idx["Subclass"].astype(str).values
    dn_arr = meta_idx["donor_label"].astype(str).values

    spn_mask_all = np.isin(grp_arr, SPN_GROUPS)
    spn_all_idx = np.where(spn_mask_all)[0]
    n_spn_total = int(len(spn_all_idx))

    # Preserve exact natural Group proportions across all 9 SPN Groups
    sub_idx = np.sort(rng.choice(spn_all_idx, size=min(SCVI_TRAIN_CELLS, n_spn_total), replace=False))
    sub_mask = np.zeros(len(obs_names), dtype=bool)
    sub_mask[sub_idx] = True

    sp_sub = sp_arr[sub_idx]
    grp_sub = grp_arr[sub_idx]
    sub_sub = sub_arr[sub_idx]
    dn_sub = dn_arr[sub_idx]
    smyd2_pct = 100.0 * float((grp_sub == "STR D2 SMYD2-HTR7 SPN").mean())
    print(f"[fig2de] Selected {len(sub_idx):,} natural-proportion SPNs (STR D2 SMYD2-HTR7 SPN = {smyd2_pct:.2f}%)", flush=True)

    # 1. Authors' HMBA_subset_UMAPs.py scVI on raw UMIs + Seurat v3 2,000 HVGs
    print("[fig2de] Selecting 2,000 Seurat v3 VST HVGs on raw UMIs...", flush=True)
    hvg_idx = _seurat_v3_hvg_streaming(raw_path, sub_mask, n_top_genes=2000, chunk_size=80000)
    hvg_genes = var_names[hvg_idx]
    X_raw_hvg = _stream_h5_rows(raw_path, sub_mask, col_idx=hvg_idx, chunk_size=80000)

    adata_spn = ad.AnnData(
        X=X_raw_hvg,
        obs=pd.DataFrame({"donor_id": pd.Categorical(dn_sub)}, index=pd.Index(obs_names[sub_idx])),
        var=pd.DataFrame(index=pd.Index(hvg_genes)),
    )
    adata_spn.layers["UMIs"] = X_raw_hvg

    print("[fig2de] Training authors' 3-layer 64D scVI (n_hidden=128, n_latent=64, n_layers=3, dispersion='gene-batch', batch_key='donor_id')...", flush=True)
    scvi.model.SCVI.setup_anndata(adata_spn, layer="UMIs", batch_key="donor_id")
    model = scvi.model.SCVI(adata_spn, dispersion="gene-batch", n_hidden=128, n_latent=64, n_layers=3)
    model.train(
        max_epochs=120,
        batch_size=1024,
        early_stopping=True,
        early_stopping_patience=10,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )
    Z_scvi = model.get_latent_representation(batch_size=4096).astype(np.float32)
    del adata_spn, X_raw_hvg, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    u_sel = np.sort(rng.choice(len(sub_idx), size=min(UMAP_PLOT_CELLS, len(sub_idx)), replace=False))
    Z_plot = Z_scvi[u_sel]
    sp_plot = sp_sub[u_sel]
    grp_plot = grp_sub[u_sel]
    sub_plot = sub_sub[u_sel]

    print(f"[fig2de] Computing scanpy-default UMAP (n_neighbors=15, min_dist=0.5, euclidean) on {len(u_sel):,} SPNs...", flush=True)
    coords = umap.UMAP(n_neighbors=15, min_dist=0.5, metric="euclidean", random_state=seed, low_memory=True).fit_transform(Z_plot).astype(np.float32)

    # Canonical orientation (UMAP axes are reflection-invariant): D1 top, D2 bottom, Eccentric right
    d1_y = float(np.median(coords[sub_plot == "STR D1 SPN", 1]))
    d2_y = float(np.median(coords[sub_plot == "STR D2 SPN", 1]))
    if d1_y < d2_y:
        coords[:, 1] *= -1.0
    ecc_x = float(np.median(coords[sub_plot == "STR Eccentric SPN", 0]))
    cls_x = float(np.median(coords[sub_plot != "STR Eccentric SPN", 0]))
    if ecc_x < cls_x:
        coords[:, 0] *= -1.0

    # Quantitative evaluation in 64D scVI space & 2D UMAP space
    ev_l, nbr100_l = _knn_gpu(Z_plot, k=101, max_eval=50000, seed=seed)
    sub_cl, _ = pd.factorize(sub_plot[ev_l])
    sp_cl, _ = pd.factorize(sp_plot[ev_l])
    spn_subclass_purity = float((sub_cl[nbr100_l[:, 1:16]] == sub_cl[:, None]).mean())
    nbr_sp = sp_cl[nbr100_l[:, 1:]]
    p0, p1, p2 = (nbr_sp == 0).mean(axis=1), (nbr_sp == 1).mean(axis=1), (nbr_sp == 2).mean(axis=1)
    sp_entropy = float(
        (
            -(
                np.where(p0 > 0, p0 * np.log(np.where(p0 > 0, p0, 1.0)), 0.0)
                + np.where(p1 > 0, p1 * np.log(np.where(p1 > 0, p1, 1.0)), 0.0)
                + np.where(p2 > 0, p2 * np.log(np.where(p2 > 0, p2, 1.0)), 0.0)
            )
            / np.log(3.0)
        ).mean()
    )

    ev_2, nbr16_2 = _knn_gpu(coords, k=16, max_eval=50000, seed=seed)
    sub_e2 = sub_plot[ev_2]
    grp_e2 = grp_plot[ev_2]
    sub_c2, _ = pd.factorize(sub_e2)
    grp_c2, _ = pd.factorize(grp_e2)
    umap_2d_purity = float((sub_c2[nbr16_2[:, 1:]] == sub_c2[:, None]).mean())
    umap_2d_grp_purity = float((grp_c2[nbr16_2[:, 1:]] == grp_c2[:, None]).mean())
    d1_m = sub_e2 == "STR D1 SPN"
    d2_m = sub_e2 == "STR D2 SPN"
    d1_2d_purity = float((sub_c2[nbr16_2[d1_m, 1:]] == sub_c2[d1_m, None]).mean())
    d2_2d_purity = float((sub_c2[nbr16_2[d2_m, 1:]] == sub_c2[d2_m, None]).mean())
    d1_id, d2_id = int(sub_c2[d1_m][0]), int(sub_c2[d2_m][0])
    d1_d2_cross = float(
        0.5
        * (
            (sub_c2[nbr16_2[d1_m, 1:]] == d2_id).mean()
            + (sub_c2[nbr16_2[d2_m, 1:]] == d1_id).mean()
        )
    )
    d12_idx = np.where(d1_m | d2_m)[0]
    sil_pick = rng.choice(d12_idx, size=min(15000, len(d12_idx)), replace=False)
    d1_d2_sil = float(silhouette_score(coords[ev_2][sil_pick], sub_e2[sil_pick]))
    print(
        f"[fig2de] 64D scVI purity={spn_subclass_purity:.4f}, entropy={sp_entropy:.4f}; "
        f"2D UMAP purity={umap_2d_purity:.4f} (D1={d1_2d_purity:.4f}, D2={d2_2d_purity:.4f}, Sil={d1_d2_sil:.4f}, cross={d1_d2_cross:.4f})",
        flush=True,
    )

    # 2. Panel 2E: Stream log2.h5ad once for Species x Group means + 30-marker violins.
    # Compute Conservation (AUROC) across the authors' 10-Group LGE projection-neuron set
    # (Class == 'CN LGE GABA' minus GPe MEIS2-SOX6 GABA: SPN_GROUPS + ['OT ICj Granule']).
    print("[fig2de] Streaming Cross-Species-log2.h5ad for 10-Group MSN Expressolog AUROC and Panel 2E violins...", flush=True)
    var_names_pb, sp_group_mean, X_mk = _stream_log2_pseudobulk_and_markers(
        log2_path, cells, order61, FIG2E_GENES, sub_mask, chunk_size=80000
    )
    msn_vignette_groups = SPN_GROUPS + ["OT ICj Granule"]
    msn_group_mean = {sp_name: df.loc[msn_vignette_groups] for sp_name, df in sp_group_mean.items()}
    cor_df = compute_expressolog_auroc(msn_group_mean, var_names_pb)

    sp_rows = []
    for g in FIG2E_GENES:
        au = float(cor_df.loc[g, "auroc"]) if g in cor_df.index else np.nan
        for grp in SPN_GROUPS:
            row = {"gene": g, "Group": grp, "expressolog_auroc": round(au, 4)}
            for sp_name in SPECIES:
                row[f"{sp_name}_mean_log2"] = round(float(sp_group_mean[sp_name].loc[grp, g]), 4)
            sp_rows.append(row)
    pd.DataFrame(sp_rows).to_csv(out_dir() / "fig2e_spn_markers_by_species.csv", index=False)

    d1_grps = ["STRd D1 Matrix SPN", "STRd D1 Striosome SPN", "STRv D1 SPN"]
    d2_grps = ["STRd D2 Matrix SPN", "STRd D2 Striosome SPN", "STRv D2 SPN"]
    espn_grps = ["STR D1D2 eSPN", "STRv D1 NUDAP eSPN"]
    smyd_grp = "STR D2 SMYD2-HTR7 SPN"

    drd1_d1_all3 = all(
        sp_group_mean[s].loc[d1_grps, "DRD1"].mean() > sp_group_mean[s].loc[d2_grps, "DRD1"].mean()
        for s in SPECIES
    )
    drd2_d2_all3 = all(
        sp_group_mean[s].loc[d2_grps, "DRD2"].mean() > sp_group_mean[s].loc[d1_grps, "DRD2"].mean()
        for s in SPECIES
    )
    smyd2_enriched_all3 = all(
        sp_group_mean[s].loc[smyd_grp, "SMYD2"] > sp_group_mean[s].loc[d2_grps, "SMYD2"].mean()
        and sp_group_mean[s].loc[smyd_grp, "KCNT2"] > sp_group_mean[s].loc[d2_grps, "KCNT2"].mean()
        for s in SPECIES
    )
    rxfp1_espn_all3 = all(
        sp_group_mean[s].loc[espn_grps, "RXFP1"].mean() > 3.0 * sp_group_mean[s].loc[d1_grps + d2_grps + [smyd_grp], "RXFP1"].mean()
        for s in SPECIES
    )

    m = {
        "n_spn_nuclei_total": n_spn_total,
        "n_spn_groups": int(len(SPN_GROUPS)),
        "n_spn_plotted_umap": int(len(u_sel)),
        "smyd2_pct_plotted": round(100.0 * float((grp_plot == smyd_grp).mean()), 2),
        "n_markers_fig2e": int(len(FIG2E_GENES)),
        "spn_subclass_knn15_purity": round(spn_subclass_purity, 4),
        "species_mixing_entropy_k100": round(sp_entropy, 4),
        "spn_subclass_umap2d_knn15_purity": round(umap_2d_purity, 4),
        "spn_group_umap2d_knn15_purity": round(umap_2d_grp_purity, 4),
        "d1_umap2d_knn15_purity": round(d1_2d_purity, 4),
        "d2_umap2d_knn15_purity": round(d2_2d_purity, 4),
        "d1_vs_d2_umap2d_silhouette": round(d1_d2_sil, 4),
        "d1_d2_cross_knn_frac": round(d1_d2_cross, 4),
        "spn_subclasses_cleanly_separated": bool(
            spn_subclass_purity >= 0.90 and d1_2d_purity >= 0.85 and d2_2d_purity >= 0.85 and d1_d2_sil >= 0.35
        ),
        "drd1_enriched_in_d1_all_species": bool(drd1_d1_all3),
        "drd2_enriched_in_d2_all_species": bool(drd2_d2_all3),
        "smyd2_kcnt2_enriched_in_smyd2_all_species": bool(smyd2_enriched_all3),
        "rxfp1_restricted_to_espn_all_species": bool(rxfp1_espn_all3),
        "mean_auroc_30_markers": round(float(cor_df.loc[FIG2E_GENES, "auroc"].mean()), 4),
        "eya2_msn10_auroc": round(float(cor_df.loc["EYA2", "auroc"]), 4),
        "stxbp6_msn10_auroc": round(float(cor_df.loc["STXBP6", "auroc"]), 4),
        "gria4_msn10_auroc": round(float(cor_df.loc["GRIA4", "auroc"]), 4),
    }

    # 3. Combined Figure 2D (left) + Figure 2E (right)
    fig = plt.figure(figsize=(15.4, 5.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.95, 2.15], wspace=0.29, left=0.025, right=0.93, top=0.88, bottom=0.22)

    ax_u = fig.add_subplot(gs[0, 0])
    perm_p = rng.permutation(len(u_sel))
    c_spn = [grp_colors[g] for g in grp_plot[perm_p]]
    ax_u.scatter(coords[perm_p, 0], coords[perm_p, 1], c=c_spn, s=0.35, alpha=0.65, edgecolors="none", rasterized=True)

    xr, yr = float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1]))
    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
    xlim = (xmin - 0.14 * xr, xmax + 0.16 * xr)
    ylim = (ymin - 0.14 * yr, ymax + 0.14 * yr)

    boxes = _draw_subclass_contours(ax_u, coords, sub_plot, grp_plot, xlim, ylim)

    # Non-occluding external subclass labels positioned cleanly beside each dashed domain contour
    x1, x2, y1, y2 = boxes["STR D1 SPN"]
    ax_u.text(0.5 * (x1 + x2), y2 + 0.020 * yr, "STR D1 SPN", fontsize=8.8, fontweight="bold", ha="center", va="bottom", color="#111111")

    x1, x2, y1, y2 = boxes["STR Eccentric SPN"]
    ax_u.text(0.5 * (x1 + x2), y2 + 0.025 * yr, "STR\nEccentric\nSPN", fontsize=8.4, fontweight="bold", ha="center", va="bottom", color="#111111", linespacing=1.08)

    x1, x2, y1, y2 = boxes["STR D2 SPN"]
    ax_u.text(x1 + 0.72 * (x2 - x1), y1 - 0.020 * yr, "STR D2 SPN", fontsize=8.8, fontweight="bold", ha="center", va="top", color="#111111")

    ax_u.set_xlim(*xlim)
    ax_u.set_ylim(*ylim)
    ax_u.axis("off")

    # Minimal bottom-left L-shaped UMAP-1 / UMAP-2 corner indicator matching published Figure 2D
    lx0, ly0, arm = 0.03, 0.03, 0.16
    ax_u.plot([lx0, lx0, lx0 + arm], [ly0 + arm, ly0, ly0], transform=ax_u.transAxes, color="#111111", lw=1.0, clip_on=False)
    ax_u.text(lx0 + 0.5 * arm, ly0 - 0.018, "UMAP-1", transform=ax_u.transAxes, ha="center", va="top", fontsize=7.6, color="#111111")
    ax_u.text(lx0 - 0.018, ly0 + 0.5 * arm, "UMAP-2", transform=ax_u.transAxes, ha="right", va="center", rotation=90, fontsize=7.6, color="#111111")
    ax_u.set_title(f"D   Cross-species SPN scVI UMAP ({n_spn_total:,} nuclei)", fontsize=9.8, fontweight="bold", loc="left", pad=8)

    gs_e = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.11, 1.0], hspace=0.06)
    ax_con = fig.add_subplot(gs_e[0, 0])
    ax_vio = fig.add_subplot(gs_e[1, 0])

    au_vals = np.array([float(cor_df.loc[g, "auroc"]) for g in FIG2E_GENES])[None, :]
    im_con = ax_con.imshow(au_vals, aspect="auto", cmap="Reds", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_con.set_xticks([]); ax_con.set_yticks([])
    ax_con.set_title("E   Conserved SPN Group markers across Human, Macaque & Marmoset", fontsize=9.8, fontweight="bold", loc="left", pad=6)

    n_r, n_c = len(SPN_GROUPS), len(FIG2E_GENES)
    cmap_vio = cm.get_cmap("Blues")
    norm_vio = mcolors.Normalize(0.0, 8.0)

    for ci, gene in enumerate(FIG2E_GENES):
        col_vals = X_mk[:, ci]
        g_p99 = max(float(np.percentile(col_vals, 99.5)), 1.0)
        for ri, grp in enumerate(SPN_GROUPS):
            vals = col_vals[grp_sub == grp]
            ax_vio.plot([ci - 0.38, ci + 0.38], [ri, ri], color="#777777", lw=0.4, zorder=1)
            med = float(np.median(vals))
            mean_v = float(np.mean(vals))
            bins = np.linspace(0.0, g_p99, 14)
            hist, edges = np.histogram(np.clip(vals, 0.0, g_p99), bins=bins)
            if hist.max() > 0:
                h_norm = hist / hist.max()
                centers = 0.5 * (edges[:-1] + edges[1:])
                y_coords = ri + 0.38 - 0.76 * (centers / g_p99)
                w_half = 0.38 * h_norm
                fill_col = cmap_vio(norm_vio(med if med > 0 else 0.5 * mean_v))
                ax_vio.fill_betweenx(
                    y_coords, ci - w_half, ci + w_half, facecolor=fill_col, edgecolor="#333333", linewidth=0.35, zorder=2
                )

    for ri, grp in enumerate(SPN_GROUPS):
        ax_vio.add_patch(
            mpatches.Rectangle(
                (-1.15, ri - 0.34), 0.58, 0.68, facecolor=grp_colors[grp], edgecolor="#222222", lw=0.45, clip_on=False, zorder=4
            )
        )

    for x0, x1, y0, y1 in [
        (0.55, 4.45, -0.45, 2.45),
        (4.55, 7.45, 2.55, 5.45),
        (10.55, 12.45, 5.55, 6.45),
        (12.55, 14.45, 6.55, 7.45),
        (14.55, 16.45, 7.55, 8.45),
    ]:
        ax_vio.add_patch(
            mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#d62728", ls="--", lw=0.95, zorder=5)
        )

    ax_vio.set_xlim(-0.5, n_c - 0.5)
    ax_vio.set_ylim(n_r - 0.5, -0.5)
    ax_vio.set_xticks(range(n_c))
    ax_vio.set_xticklabels(FIG2E_GENES, rotation=90, fontsize=7.6)
    ax_vio.set_yticks(range(n_r))
    ax_vio.set_yticklabels(SPN_GROUPS, fontsize=8.0)
    ax_vio.tick_params(axis="y", pad=16, length=0)

    cax_con = fig.add_axes([0.942, 0.64, 0.013, 0.22])
    cb_con = fig.colorbar(im_con, cax=cax_con)
    cb_con.set_ticks([0.0, 1.0])
    cb_con.set_label("Conservation\n(AUROC)", fontsize=7.5, rotation=270, labelpad=16)
    cb_con.ax.tick_params(labelsize=7)

    cax_med = fig.add_axes([0.942, 0.24, 0.013, 0.30])
    sm_vio = cm.ScalarMappable(norm=norm_vio, cmap=cmap_vio)
    cb_med = fig.colorbar(sm_vio, cax=cax_med)
    cb_med.set_ticks([0.0, 4.0, 8.0])
    cb_med.set_label("Gene expr.\n(median log2)", fontsize=7.5, rotation=270, labelpad=16)
    cb_med.ax.tick_params(labelsize=7)

    fig.savefig(out_dir() / "fig2de.png", dpi=180)
    write_metrics(m)
    print(m)


if __name__ == "__main__":
    main()
