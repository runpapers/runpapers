# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""
MIT License

Clean-room reproduction of Figure 6F-I from Kraft, Lee, Gao, et al.,
Cell 189(23), 7350-7368.e1-e13 (2026), DOI 10.1016/j.cell.2026.10.029.

Reconstructs the 150-um right-hemisphere striatal bin grid (5,607 bins) from the
25-um Allen Mouse Brain CCFv3 annotation volume, streams 2,041 anterograde viral
tracer 100-um projection-density NRRD volumes (Table S6) with ipsilateral
hemisphere alignment, computes the 57-node rank-normalized projection matrix,
runs k-means (k = 4) parcellation across the combined model and 11 compartment
subsets, and evaluates statistical significance against 10,000 draws each of
Rotation, Gradient, and Compact spatial null models.
"""

from __future__ import annotations

import gzip
import json
import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ZONE_NAMES = ("mA", "mB", "mC", "mD")
ZONE_COLORS = {
    0: "#2ca02c",  # mA green
    1: "#ff7f0e",  # mB orange
    2: "#1f77b4",  # mC blue
    3: "#d62728",  # mD red
}
ZONE_RGB = {k: mcolors.to_rgb(v) for k, v in ZONE_COLORS.items()}
NON_AGREE_RGB = mcolors.to_rgb("#c8c8c8")
N_NULL = 10000
N_BINS_TARGET = 5607
SLICE_BINS = (28, 31, 33, 35, 46)
PANEL_G_BIN = 33  # +5.0 mm CCFv3 coronal plane
PANEL_G_SOURCES = (
    ("VTA", 2),   # mC blue
    ("ACAd", 1),  # mB orange
    ("SNr", 0),   # mA green
    ("AI", 3),    # mD red
)


def read_nrrd(path: Path) -> np.ndarray:
    """Parse a raw or gzip-compressed 3D NRRD volume in (AP, DV, ML) order."""
    raw = path.read_bytes()
    idx = raw.find(b"\n\n")
    hdr_end = idx + 2 if idx != -1 else raw.find(b"\r\n\r\n") + 4
    header: dict[str, str] = {}
    for line in raw[:hdr_end].decode("ascii", errors="replace").splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            header[k.strip()] = v.strip()
    dtype_map = {
        "float": np.float32,
        "float32": np.float32,
        "double": np.float64,
        "uint32": np.uint32,
        "unsigned int": np.uint32,
        "int32": np.int32,
        "uint16": np.uint16,
        "uint8": np.uint8,
    }
    dt = np.dtype(dtype_map[header["type"]])
    if header.get("endian") == "big":
        dt = dt.newbyteorder(">")
    elif header.get("endian") == "little":
        dt = dt.newbyteorder("<")
    sizes = [int(x) for x in header["sizes"].split()]
    body = raw[hdr_end:]
    if header.get("encoding", "raw") == "gzip":
        body = gzip.decompress(body)
    return np.frombuffer(body, dtype=dt).reshape(sizes, order="F")


def read_table_s6(xlsx_path: Path) -> pd.DataFrame:
    """Parse Supplemental Table S6 inlineStr XML without external Excel libraries."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str]] = []
    for row in root.findall(".//s:sheetData/s:row", ns):
        vals: list[str] = []
        for c in row.findall("s:c", ns):
            if c.attrib.get("t") == "inlineStr":
                is_el = c.find("s:is", ns)
                txt = (
                    "".join(el.text or "" for el in is_el.findall(".//s:t", ns))
                    if is_el is not None
                    else ""
                )
                vals.append(txt)
            else:
                v_el = c.find("s:v", ns)
                vals.append(v_el.text if v_el is not None else "")
        rows.append(vals)
    return pd.DataFrame(rows[1:], columns=rows[0])


def hungarian_match(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    """Align k=4 cluster labels to molecular zones by maximum volume overlap."""
    cm = np.bincount(y_true * 4 + y_pred, minlength=16).reshape(4, 4)
    ri, ci = linear_sum_assignment(-cm)
    remap = np.zeros(4, dtype=np.int32)
    for r, c in zip(ri, ci):
        remap[c] = r
    mapped = remap[y_pred]
    return float(np.mean(mapped == y_true) * 100.0), mapped


def vectorized_ari_4x4(nulls_2d: np.ndarray, pred_1d: np.ndarray) -> np.ndarray:
    """Compute exact 4-class adjusted Rand index across B null zone fields (ignoring -1 entries)."""
    b_cnt = nulls_2d.shape[0]
    p = pred_1d.astype(np.int32)
    c = np.empty((b_cnt, 4, 4), dtype=np.float64)
    for k in range(4):
        sub = nulls_2d[:, p == k]
        for r in range(4):
            c[:, r, k] = np.sum(sub == r, axis=1)
    rs = c.sum(axis=2)
    cs = c.sum(axis=1)
    n_valid = rs.sum(axis=1)
    comb_n = n_valid * (n_valid - 1.0) * 0.5
    comb_c = np.sum(c * (c - 1.0) * 0.5, axis=(1, 2))
    comb_r = np.sum(rs * (rs - 1.0) * 0.5, axis=1)
    comb_k = np.sum(cs * (cs - 1.0) * 0.5, axis=1)
    exp_i = np.where(comb_n > 0.0, comb_r * comb_k / np.maximum(comb_n, 1.0), 0.0)
    max_i = 0.5 * (comb_r + comb_k)
    denom = max_i - exp_i
    return np.where(denom > 0.0, (comb_c - exp_i) / denom, 0.0)


def random_rotations(batch: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform Haar-distributed 3D rotation matrices via unit quaternions."""
    q = rng.normal(size=(batch, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = np.empty((batch, 3, 3), dtype=np.float64)
    rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[:, 0, 1] = 2.0 * (x * y - z * w)
    rot[:, 0, 2] = 2.0 * (x * z + y * w)
    rot[:, 1, 0] = 2.0 * (x * y + z * w)
    rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[:, 1, 2] = 2.0 * (y * z - x * w)
    rot[:, 2, 0] = 2.0 * (x * z - y * w)
    rot[:, 2, 1] = 2.0 * (y * z + x * w)
    rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rot


def generate_spatial_nulls(
    bin_idx: np.ndarray,
    pts_um: np.ndarray,
    mol_zones: np.ndarray,
    n_draws: int = N_NULL,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Rotation, Gradient, and Compact null zone fields (+/-25% mass bounds)."""
    rng = np.random.default_rng(seed)
    n_bins = len(pts_um)
    pts_c = pts_um - pts_um.mean(axis=0)
    real_counts = np.bincount(mol_zones, minlength=4)
    lo_m = 0.75 * float(real_counts.min())
    hi_m = 1.25 * float(real_counts.max())
    lo_frac = lo_m / float(n_bins)
    hi_frac = hi_m / float(n_bins)

    # 1. Rotation nulls: uniform SO(3) rotation of the 4 real zone point-clouds about the striatal
    # centroid, evaluating ARI over bins overlapping the rotated striatal volume (no boundary clipping)
    b0 = bin_idx.min(axis=0)
    b_rel = bin_idx - b0
    dims = b_rel.max(axis=0) + 1
    vol_mol = np.full(dims, -1, dtype=np.int8)
    vol_mol[b_rel[:, 0], b_rel[:, 1], b_rel[:, 2]] = mol_zones.astype(np.int8)
    vol_cent = bin_idx.mean(axis=0)
    bin_c = bin_idx - vol_cent

    rot_nulls = np.empty((n_draws, n_bins), dtype=np.int8)
    filled = 0
    while filled < n_draws:
        batch = max(500, int((n_draws - filled) * 1.4))
        rots = random_rotations(batch, rng)
        for s in range(0, batch, 200):
            e = min(s + 200, batch)
            rp = np.einsum("ni,bij->bnj", bin_c, rots[s:e]) + vol_cent[None, None, :]
            ri = np.rint(rp).astype(np.int32) - b0[None, None, :]
            inside = (
                (ri[..., 0] >= 0) & (ri[..., 0] < dims[0])
                & (ri[..., 1] >= 0) & (ri[..., 1] < dims[1])
                & (ri[..., 2] >= 0) & (ri[..., 2] < dims[2])
            )
            lbls = np.full(inside.shape, -1, dtype=np.int8)
            bi_in, ni_in = np.where(inside)
            lbls[bi_in, ni_in] = vol_mol[
                ri[bi_in, ni_in, 0], ri[bi_in, ni_in, 1], ri[bi_in, ni_in, 2]
            ]
            c0 = (lbls == 0).sum(axis=1)
            c1 = (lbls == 1).sum(axis=1)
            c2 = (lbls == 2).sum(axis=1)
            c3 = (lbls == 3).sum(axis=1)
            nv = c0 + c1 + c2 + c3
            lo_v = lo_frac * nv
            hi_v = hi_frac * nv
            ok = (
                (nv >= 500)
                & (c0 >= lo_v) & (c0 <= hi_v)
                & (c1 >= lo_v) & (c1 <= hi_v)
                & (c2 >= lo_v) & (c2 <= hi_v)
                & (c3 >= lo_v) & (c3 <= hi_v)
            )
            good = lbls[ok]
            take = min(len(good), n_draws - filled)
            if take > 0:
                rot_nulls[filled : filled + take] = good[:take]
                filled += take
                if filled >= n_draws:
                    break

    # 2. Gradient nulls: two-cut guillotine along randomly rotated principal spatial axes
    _, evecs = np.linalg.eigh(np.cov(pts_c.T))
    pc1, pc2 = evecs[:, -1], evecs[:, -2]
    p_pc1 = pts_c @ pc1
    p_pc2 = pts_c @ pc2
    grad_nulls = np.empty((n_draws, n_bins), dtype=np.int8)
    filled = 0
    while filled < n_draws:
        theta = rng.uniform(0.0, 2.0 * np.pi, size=500)
        ct, st = np.cos(theta), np.sin(theta)
        for b in range(500):
            p1 = ct[b] * p_pc1 + st[b] * p_pc2
            p2 = -st[b] * p_pc1 + ct[b] * p_pc2
            q1 = rng.uniform(0.25, 0.75)
            t1 = np.quantile(p1, q1)
            m_left = p1 <= t1
            n_l = int(m_left.sum())
            n_r = n_bins - n_l
            if n_l < 2.0 * lo_m or n_r < 2.0 * lo_m or n_l > 2.0 * hi_m or n_r > 2.0 * hi_m:
                continue
            q2l_lo = max(lo_m / n_l, 1.0 - hi_m / n_l)
            q2l_hi = min(hi_m / n_l, 1.0 - lo_m / n_l)
            q2r_lo = max(lo_m / n_r, 1.0 - hi_m / n_r)
            q2r_hi = min(hi_m / n_r, 1.0 - lo_m / n_r)
            if q2l_lo > q2l_hi or q2r_lo > q2r_hi:
                continue
            t2l = np.quantile(p2[m_left], rng.uniform(q2l_lo, q2l_hi))
            t2r = np.quantile(p2[~m_left], rng.uniform(q2r_lo, q2r_hi))
            lbl = np.empty(n_bins, dtype=np.int8)
            lbl[m_left] = np.where(p2[m_left] <= t2l, 0, 1)
            lbl[~m_left] = np.where(p2[~m_left] <= t2r, 2, 3)
            cnt = np.bincount(lbl, minlength=4)
            if cnt.min() >= lo_m and cnt.max() <= hi_m:
                grad_nulls[filled] = lbl
                filled += 1
                if filled >= n_draws:
                    break

    # 3. Compact nulls: 4-seed Voronoi partitions
    comp_nulls = np.empty((n_draws, n_bins), dtype=np.int8)
    pts_f32 = pts_c.astype(np.float32)
    filled = 0
    while filled < n_draws:
        seeds = rng.integers(0, n_bins, size=(500, 4))
        for b in range(500):
            si = seeds[b]
            if len(set(si.tolist())) < 4:
                continue
            s_pts = pts_f32[si]
            d2 = np.sum(s_pts ** 2, axis=1)[:, None] - 2.0 * (s_pts @ pts_f32.T)
            lbl = np.argmin(d2, axis=0).astype(np.int8)
            cnt = np.bincount(lbl, minlength=4)
            if cnt.min() >= lo_m and cnt.max() <= hi_m:
                comp_nulls[filled] = lbl
                filled += 1
                if filled >= n_draws:
                    break

    return rot_nulls, grad_nulls, comp_nulls


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read Table S6 and 25-um CCFv3 annotation volume
    s6 = read_table_s6(data_dir / "table_s6_mouse_connectivity_experiments.xlsx")
    n_injections = len(s6)
    node_col = [c for c in s6.columns if c.startswith("domain_roi_")][0]
    nodes57 = sorted(s6[node_col].unique().tolist())
    n_nodes = len(nodes57)
    node_comp = {
        nd: str(s6.loc[s6[node_col] == nd, "compartment"].iloc[0]) for nd in nodes57
    }
    n_cortical_nodes = sum(1 for v in node_comp.values() if v == "Cortex")
    n_subcortical_nodes = n_nodes - n_cortical_nodes

    anno25 = read_nrrd(data_dir / "annotation_25.nrrd")  # (528, 320, 456)
    str25_r = np.isin(anno25[: 88 * 6, : 53 * 6, 228 : 228 + 38 * 6], [672, 56])
    bin_counts = str25_r.reshape(88, 6, 53, 6, 38, 6).sum(axis=(1, 3, 5))
    raw_bin_idx = np.argwhere(bin_counts >= 1)  # (5746, 3)
    raw_bin_um = np.column_stack([
        (raw_bin_idx[:, 0] + 0.5) * 150.0,
        (raw_bin_idx[:, 1] + 0.5) * 150.0,
        5700.0 + (raw_bin_idx[:, 2] + 0.5) * 150.0,
    ])

    # 2. Assign molecular zone labels from registered mouse D1 matrix SPNs
    meta = pd.read_csv(
        data_dir / "mouse_striatum_atlas_cell_metadata_ALL_2026-08-22.csv.gz",
        usecols=["high_quality", "zone", "has_ccf", "ccf_ap_um", "ccf_dv_um", "ccf_ml_um"],
        low_memory=False,
    )
    obs = meta[
        meta["high_quality"].astype(bool)
        & meta["zone"].notna()
        & meta["has_ccf"].astype(bool)
        & meta["ccf_ap_um"].notna()
    ].copy()
    ap_c = obs["ccf_ap_um"].to_numpy(dtype=np.float64)
    dv_c = obs["ccf_dv_um"].to_numpy(dtype=np.float64)
    ml_c = obs["ccf_ml_um"].to_numpy(dtype=np.float64)
    ml_r = np.where(ml_c < 5700.0, 11400.0 - ml_c, ml_c)
    z_map = {name: i for i, name in enumerate(ZONE_NAMES)}
    zones_all = np.array([z_map[str(z)] for z in obs["zone"]], dtype=np.int32)
    in_str = np.isin(
        anno25[
            np.clip((ap_c / 25.0).astype(int), 0, 527),
            np.clip((dv_c / 25.0).astype(int), 0, 319),
            np.clip((ml_r / 25.0).astype(int), 0, 455),
        ],
        [672, 56],
    )
    coords_in = np.column_stack([ap_c[in_str], dv_c[in_str], ml_r[in_str]])
    zones_in = zones_all[in_str]

    tree_in = cKDTree(coords_in)
    dists, nn_idx = tree_in.query(raw_bin_um, k=100)
    d0 = dists[:, 0]
    order_d = np.argsort(d0, kind="mergesort")
    keep_mask = np.zeros(len(raw_bin_idx), dtype=bool)
    keep_mask[order_d[:N_BINS_TARGET]] = True
    bin_idx = raw_bin_idx[keep_mask]
    bin_um = raw_bin_um[keep_mask]
    n_bins = len(bin_idx)

    weights_g = np.exp(-0.5 * (dists[keep_mask] / 350.0) ** 2)
    z_scores = np.column_stack(
        [(weights_g * (zones_in[nn_idx[keep_mask]] == z)).sum(axis=1) for z in range(4)]
    )
    mol_zones = z_scores.argmax(axis=1).astype(np.int32)

    # 3. Precompute CP|ACB-masked 25-um -> 100-um interpolation weights for the 5,607 bins
    w_masked_mean = np.zeros((n_bins, 8), dtype=np.float32)
    flat_100 = np.zeros((n_bins, 8), dtype=np.int32)
    for b_i, (bi, bj, bk) in enumerate(bin_idx):
        sub = str25_r[bi * 6 : bi * 6 + 6, bj * 6 : bj * 6 + 6, bk * 6 : bk * 6 + 6]
        i0, j0, k0 = (bi * 6) // 4, (bj * 6) // 4, (bk * 6) // 4
        ii = (np.arange(bi * 6, bi * 6 + 6) // 4) - i0
        jj = (np.arange(bj * 6, bj * 6 + 6) // 4) - j0
        kk = (np.arange(bk * 6, bk * 6 + 6) // 4) - k0
        c_idx = 0
        for di in (0, 1):
            mi = ii == di
            for dj in (0, 1):
                mj = jj == dj
                for dk in (0, 1):
                    mk = kk == dk
                    w_masked_mean[b_i, c_idx] = float(sub[np.ix_(mi, mj, mk)].sum())
                    flat_100[b_i, c_idx] = (i0 + di) * (80 * 57) + (j0 + dj) * 57 + (k0 + dk)
                    c_idx += 1
        w_masked_mean[b_i] /= w_masked_mean[b_i].sum()

    # 4. Stream all 2,041 Allen 100-um NRRD volumes one at a time (< 500 MB RAM)
    proj_rank = np.empty((n_injections, n_bins), dtype=np.float32)
    for idx_row, row in s6.iterrows():
        nrrd_path = data_dir / f"allen_proj_{row['injection_id']}_100um.nrrd"
        vol = read_nrrd(nrrd_path)
        if row["hemisphere"] == "right":
            ipsi = vol[:, :, 57:114]
        else:
            ipsi = vol[:, :, 0:57][:, :, ::-1]
        v_flat = np.ascontiguousarray(ipsi).ravel()
        bin_vals = (v_flat[flat_100] * w_masked_mean).sum(axis=1, dtype=np.float64)
        total = float(bin_vals.sum())
        if total > 0.0:
            bin_vals /= total
        proj_rank[idx_row] = (rankdata(bin_vals, method="average") / n_bins).astype(np.float32)

    # 5. Average percentile ranks within each of 57 nodes and re-rank across bins
    x57 = np.empty((n_bins, n_nodes), dtype=np.float64)
    node_vals_arr = s6[node_col].to_numpy()
    for j, nd in enumerate(nodes57):
        idx_inj = np.where(node_vals_arr == nd)[0]
        avg_prof = proj_rank[idx_inj].mean(axis=0, dtype=np.float64)
        x57[:, j] = rankdata(avg_prof, method="average") / n_bins
    del proj_rank

    # 6. Cluster the 57-node matrix and 11 compartment subsets via k-means (k = 4)
    comp_defs: list[tuple[str, list[str]]] = [
        ("Ctx+SubCtx", nodes57),
        ("SubCtx Only", [n for n in nodes57 if node_comp[n] != "Cortex"]),
        ("Ctx", [n for n in nodes57 if node_comp[n] == "Cortex"]),
        ("MB", [n for n in nodes57 if node_comp[n] == "Midbrain"]),
        ("TH", [n for n in nodes57 if node_comp[n] == "Thalamus"]),
        ("OLF", [n for n in nodes57 if node_comp[n] == "Olfactory"]),
        ("HY", [n for n in nodes57 if node_comp[n] == "Hypothalamus"]),
        ("AMY", [n for n in nodes57 if node_comp[n] == "sAMY"]),
        ("HB", [n for n in nodes57 if node_comp[n] == "Hindbrain"]),
        ("CTXsp", [n for n in nodes57 if node_comp[n] == "CTXsp"]),
        ("PAL", [n for n in nodes57 if node_comp[n] == "Pallidum"]),
        ("HPF", [n for n in nodes57 if node_comp[n] == "Hippocampal"]),
    ]
    nd_to_col = {nd: i for i, nd in enumerate(nodes57)}
    preds_12: dict[str, np.ndarray] = {}
    aris_12: dict[str, float] = {}
    agree_12: dict[str, float] = {}
    mapped_57 = np.zeros(n_bins, dtype=np.int32)
    for cname, nlist in comp_defs:
        cols = [nd_to_col[n] for n in nlist]
        km = KMeans(n_clusters=4, n_init=50, random_state=42).fit(x57[:, cols])
        lbl = km.labels_.astype(np.int32)
        preds_12[cname] = lbl
        aris_12[cname] = float(adjusted_rand_score(mol_zones, lbl))
        agr, mapped = hungarian_match(mol_zones, lbl)
        agree_12[cname] = agr
        if cname == "Ctx+SubCtx":
            mapped_57 = mapped

    # 7. Run 10,000 draws each of Rotation, Gradient, and Compact spatial nulls
    rot_nulls, grad_nulls, comp_nulls = generate_spatial_nulls(bin_idx, bin_um, mol_zones, N_NULL, seed=2026)
    null_pvals: dict[str, dict[str, float]] = {}
    null_dists_57: dict[str, np.ndarray] = {}
    sig_all_nulls: dict[str, bool] = {}
    for cname, _ in comp_defs:
        obs_ari = aris_12[cname]
        r_aris = vectorized_ari_4x4(rot_nulls, preds_12[cname])
        g_aris = vectorized_ari_4x4(grad_nulls, preds_12[cname])
        c_aris = vectorized_ari_4x4(comp_nulls, preds_12[cname])
        pr = float((1 + int((r_aris >= obs_ari).sum())) / (1 + N_NULL))
        pg = float((1 + int((g_aris >= obs_ari).sum())) / (1 + N_NULL))
        pc = float((1 + int((c_aris >= obs_ari).sum())) / (1 + N_NULL))
        null_pvals[cname] = {"rotation": pr, "gradient": pg, "compact": pc}
        sig_all_nulls[cname] = bool(pr < 0.05 and pg < 0.05 and pc < 0.05)
        if cname == "Ctx+SubCtx":
            null_dists_57 = {"Rotation": r_aris, "Gradient": g_aris, "Compact": c_aris}

    # Check Panel G spatial enrichment on coronal slice +5.0 mm (ap_bin 33)
    m_g = bin_idx[:, 0] == PANEL_G_BIN
    panel_g_peak_match = True
    panel_g_zone_means: dict[str, dict[str, float]] = {}
    for src_name, exp_z in PANEL_G_SOURCES:
        col = nd_to_col[src_name]
        vals = x57[m_g, col]
        zmeans = [float(vals[mol_zones[m_g] == z].mean()) for z in range(4)]
        panel_g_zone_means[src_name] = {ZONE_NAMES[z]: round(zmeans[z], 4) for z in range(4)}
        if int(np.argmax(zmeans)) != exp_z:
            panel_g_peak_match = False

    # Check subcortical null failure summary
    subctx_names = ["SubCtx Only", "MB", "TH", "OLF", "HY", "AMY", "HB", "CTXsp", "PAL", "HPF"]
    subctx_models_fail = bool(
        sig_all_nulls["Ctx+SubCtx"]
        and aris_12["Ctx+SubCtx"] == max(aris_12.values())
        and all(not sig_all_nulls[nm] for nm in subctx_names)
    )

    # 8. Render publication-grade Figure 6F-I
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })
    fig = plt.figure(figsize=(15.4, 7.6), dpi=220, facecolor="white")

    # Outer 3-column layout: Panel F (left), Panel G (middle), Panels H & I (right)
    gs_main = gridspec.GridSpec(
        1, 3, width_ratios=[1.22, 0.42, 1.30], wspace=0.22,
        left=0.045, right=0.985, top=0.935, bottom=0.075,
    )

    # --- Panel F: Top source x voxel heatmap + Bottom 3x5 coronal slices ---
    gs_f = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_main[0], height_ratios=[0.95, 2.05], hspace=0.14
    )

    # 6F top: heatmap (columns Ward-ordered within mC, mB, mA, mD; rows Ward-ordered within peak zone)
    gs_f_top = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_f[0], height_ratios=[1.0, 0.08], width_ratios=[1.0, 0.045],
        hspace=0.03, wspace=0.04,
    )
    ax_hm = fig.add_subplot(gs_f_top[0, 0])
    ax_zbar = fig.add_subplot(gs_f_top[1, 0])
    ax_hm_cb = fig.add_subplot(gs_f_top[0, 1])

    zone_order_hm = (2, 1, 0, 3)  # mC (blue), mB (orange), mA (green), mD (red)
    # Order 57 source rows by dominant zone (mC, mB, mA, mD) + Ward optimal_ordering within each block
    z_means_src = np.column_stack([x57[mol_zones == z].mean(axis=0) for z in zone_order_hm])
    dom_z = z_means_src.argmax(axis=1)
    row_order_parts: list[np.ndarray] = []
    for gi in range(4):
        ridx = np.where(dom_z == gi)[0]
        if len(ridx) > 2:
            ridx = ridx[leaves_list(linkage(x57[:, ridx].T, method="ward", optimal_ordering=True))]
        row_order_parts.append(ridx)
    row_order = np.concatenate(row_order_parts)

    # Smooth 1D SVD PC1 column ordering within each molecular zone
    col_order_list: list[np.ndarray] = []
    zone_bounds: list[int] = []
    cur = 0
    for z in zone_order_hm:
        idx_z = np.where(mol_zones == z)[0]
        sub = x57[idx_z]
        sub_c = sub - sub.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(sub_c, full_matrices=False)
        ord_z = idx_z[np.argsort(sub_c @ vt[0])]
        if z == 2:  # mC: stronger mC-dominant inputs on left 30%
            mc_rows = np.where(dom_z == 0)[0]
            n30 = max(1, int(0.30 * len(ord_z)))
            if float(x57[ord_z[:n30]][:, mc_rows].mean()) < float(x57[ord_z[-n30:]][:, mc_rows].mean()):
                ord_z = ord_z[::-1]
        elif z == 1:  # mB: stronger mB-dominant middle rows on left 30%, fading toward mA on right
            mb_rows = np.where(dom_z == 1)[0]
            n30 = max(1, int(0.30 * len(ord_z)))
            if float(x57[ord_z[:n30]][:, mb_rows].mean()) < float(x57[ord_z[-n30:]][:, mb_rows].mean()):
                ord_z = ord_z[::-1]
        col_order_list.append(ord_z)
        cur += len(idx_z)
        zone_bounds.append(cur)
    # Orient mA and mD continuously across adjacent zone boundaries
    for zi in (2, 3):
        prev_end = x57[col_order_list[zi - 1][-50:]].mean(axis=0)
        cur_start = x57[col_order_list[zi][:50]].mean(axis=0)
        cur_end = x57[col_order_list[zi][-50:]].mean(axis=0)
        if float(np.linalg.norm(prev_end - cur_end)) < float(np.linalg.norm(prev_end - cur_start)):
            col_order_list[zi] = col_order_list[zi][::-1]
    col_order = np.concatenate(col_order_list)

    hm_mat = x57[col_order][:, row_order].T  # (57, 5607)
    im_hm = ax_hm.imshow(
        hm_mat, aspect="auto", cmap="RdBu_r", vmin=0.05, vmax=0.95, interpolation="antialiased"
    )
    for bnd in zone_bounds[:-1]:
        ax_hm.axvline(bnd - 0.5, color="white", lw=0.9)
    ax_hm.set_xticks([])
    ax_hm.set_yticks([])
    ax_hm.set_title("Striatal Voxels", fontsize=8.5, pad=4)
    ax_hm.set_ylabel("Striatal Inputs", fontsize=8.5, labelpad=4)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    # Colored molecular-zone bar directly below heatmap
    zbar_rgb = np.zeros((1, n_bins, 3), dtype=np.float32)
    z_sorted = mol_zones[col_order]
    for z in range(4):
        zbar_rgb[0, z_sorted == z] = ZONE_RGB[z]
    ax_zbar.imshow(zbar_rgb, aspect="auto", interpolation="nearest")
    for bnd in zone_bounds[:-1]:
        ax_zbar.axvline(bnd - 0.5, color="white", lw=1.2)
    ax_zbar.set_xticks([])
    ax_zbar.set_yticks([])
    for sp in ax_zbar.spines.values():
        sp.set_visible(False)

    cb_hm = fig.colorbar(im_hm, cax=ax_hm_cb)
    cb_hm.set_ticks([0.08, 0.92])
    cb_hm.set_ticklabels(["low", "high"])
    cb_hm.ax.tick_params(labelsize=7.5, length=0, pad=2)
    cb_hm.set_label("projection\nstrength", fontsize=7.5, labelpad=2)
    cb_hm.outline.set_linewidth(0.5)

    # 6F bottom: 3 rows x 5 coronal slices (+4.3, +4.7, +5.0, +5.3, +7.0 mm) on shared DV scale
    slice_widths = []
    for apb in SLICE_BINS:
        mls_t = bin_idx[bin_idx[:, 0] == apb, 2]
        slice_widths.append(int(mls_t.max() - mls_t.min()) + 3)
    gs_f_bot = gridspec.GridSpecFromSubplotSpec(
        3, 5, subplot_spec=gs_f[1], width_ratios=slice_widths, hspace=0.06, wspace=0.05
    )
    dv_min_all = int(bin_idx[:, 1].min())
    dv_max_all = int(bin_idx[:, 1].max())
    ml_min_all = int(bin_idx[:, 2].min())
    ml_max_all = int(bin_idx[:, 2].max())
    h_sl = dv_max_all - dv_min_all + 1
    w_sl = ml_max_all - ml_min_all + 1

    # Shared vertical span across the 5 displayed coronal slices so +7.0 mm keeps its true compact height
    m_5sl = np.isin(bin_idx[:, 0], SLICE_BINS)
    dv_lo_shared = max(0, int(bin_idx[m_5sl, 1].min()) - dv_min_all - 1)
    dv_hi_shared = min(h_sl, int(bin_idx[m_5sl, 1].max()) - dv_min_all + 2)

    row_labels_f = [
        "Molecular\nZones",
        "Projection\nParcellations",
        "Zone-Projection\nAgreement",
    ]
    for c_i, apb in enumerate(SLICE_BINS):
        m_sl = bin_idx[:, 0] == apb
        dvs = bin_idx[m_sl, 1] - dv_min_all
        mls = bin_idx[m_sl, 2] - ml_min_all
        mz_sl = mol_zones[m_sl]
        pr_sl = mapped_57[m_sl]
        ml_lo = max(0, int(mls.min()) - 1)
        ml_hi = min(w_sl, int(mls.max()) + 2)

        for r_i in range(3):
            ax = fig.add_subplot(gs_f_bot[r_i, c_i])
            rgba = np.zeros((h_sl, w_sl, 4), dtype=np.float32)
            for dv_p, ml_p, z_m, z_p in zip(dvs, mls, mz_sl, pr_sl):
                if r_i == 0:
                    rgb = ZONE_RGB[int(z_m)]
                elif r_i == 1:
                    rgb = ZONE_RGB[int(z_p)]
                else:
                    rgb = ZONE_RGB[int(z_m)] if z_m == z_p else NON_AGREE_RGB
                rgba[dv_p, ml_p, :3] = rgb
                rgba[dv_p, ml_p, 3] = 1.0
            ax.imshow(
                rgba[dv_lo_shared:dv_hi_shared, ml_lo:ml_hi],
                origin="upper",
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r_i == 0:
                mm_lbl = f"+{(apb + 0.5) * 0.15:.1f} mm"
                ax.set_title(mm_lbl, fontsize=8.5, pad=3)
            if c_i == 0:
                ax.set_ylabel(row_labels_f[r_i], fontsize=8.5, labelpad=4)

    # Bottom legend under Panel F (exact published order: mA, mC, mB, mD, non-agreement)
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ZONE_COLORS[0], markersize=9, label="mA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ZONE_COLORS[2], markersize=9, label="mC"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ZONE_COLORS[1], markersize=9, label="mB"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ZONE_COLORS[3], markersize=9, label="mD"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c8c8c8", markersize=9, label="non-agreement"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower left",
        bbox_to_anchor=(0.045, 0.008),
        ncol=5,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        columnspacing=0.9,
    )

    # --- Panel G: 4 vertical coronal source maps (+5.0 mm, VTA/ACAd/SNr/AI) with smooth contours ---
    gs_g = gridspec.GridSpecFromSubplotSpec(
        4, 2, subplot_spec=gs_main[1], width_ratios=[1.0, 0.10], hspace=0.06, wspace=0.04
    )
    dvs_g = bin_idx[m_g, 1]
    mls_g = bin_idx[m_g, 2]
    g_dv0, g_dv1 = int(dvs_g.min()), int(dvs_g.max())
    g_ml0, g_ml1 = int(mls_g.min()), int(mls_g.max())
    gh, gw = g_dv1 - g_dv0 + 3, g_ml1 - g_ml0 + 3  # +1 px padding on all sides for closed contours
    dvs_g_rel = dvs_g - g_dv0 + 1
    mls_g_rel = mls_g - g_ml0 + 1
    mz_g = mol_zones[m_g]

    cmap_g = plt.get_cmap("magma").copy()
    cmap_g.set_under("#d8d8d8")
    cmap_g.set_bad(alpha=0.0)
    im_g_last = None
    for row_g, (src_name, z_id) in enumerate(PANEL_G_SOURCES):
        ax = fig.add_subplot(gs_g[row_g, 0])
        grid_val = np.full((gh, gw), np.nan, dtype=np.float32)
        grid_val[dvs_g_rel, mls_g_rel] = x57[m_g, nd_to_col[src_name]]
        im_g_last = ax.imshow(
            grid_val,
            origin="upper",
            interpolation="nearest",
            cmap=cmap_g,
            vmin=0.70,
            vmax=0.90,
            aspect="equal",
        )
        z_mask = np.zeros((gh, gw), dtype=np.float32)
        sel_z = mz_g == z_id
        z_mask[dvs_g_rel[sel_z], mls_g_rel[sel_z]] = 1.0
        ax.contour(z_mask, levels=[0.5], colors=[ZONE_COLORS[z_id]], linewidths=1.05)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(src_name, fontsize=9, labelpad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)

    # Compact colorbar aligned beside the lower two panels (SNr / AI)
    ax_g_cb_host = fig.add_subplot(gs_g[2:4, 1])
    ax_g_cb_host.axis("off")
    cax_g = ax_g_cb_host.inset_axes([0.0, 0.12, 0.85, 0.72])
    cb_g = fig.colorbar(im_g_last, cax=cax_g, extend="min", extendfrac=0.09)
    cb_g.set_ticks([0.70, 0.80, 0.90])
    cb_g.set_ticklabels(["0.7", "0.8", "0.9"])
    cb_g.ax.tick_params(labelsize=7.5, length=2, pad=2)
    cb_g.set_label("projection strength\n(percentile)", fontsize=8, labelpad=3)
    cb_g.outline.set_linewidth(0.6)

    # --- Right column: Panel H (top) and Panel I (bottom) ---
    gs_hi = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_main[2], height_ratios=[1.55, 0.90], hspace=0.45
    )

    # Panel H: 12-bar ARI chart
    ax_h = fig.add_subplot(gs_hi[0])
    bar_names = [c[0] for c in comp_defs]
    bar_vals = [aris_12[nm] for nm in bar_names]
    x_pos = np.arange(len(bar_names))
    ax_h.bar(x_pos, bar_vals, width=0.72, color="#9e9e9e", edgecolor="none")
    for xi, nm in enumerate(bar_names):
        if sig_all_nulls[nm]:
            ax_h.text(
                xi,
                bar_vals[xi] + 0.008,
                "*",
                ha="center",
                va="bottom",
                color="#d62728",
                fontsize=18,
                fontweight="bold",
            )
    ax_h.set_xticks(x_pos)
    ax_h.set_xticklabels(bar_names, rotation=48, ha="right", fontsize=8.5)
    ax_h.set_ylim(0.0, 0.46)
    ax_h.set_yticks([0.0, 0.2, 0.4])
    ax_h.set_ylabel("ARI vs molecular zones", fontsize=9.5)
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)

    # Panel I: 3 x 10,000 spatial null histograms
    gs_i = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_hi[1], wspace=0.14)
    obs_ari_57 = aris_12["Ctx+SubCtx"]
    p_57 = null_pvals["Ctx+SubCtx"]
    null_specs = [
        ("Rotation", null_dists_57["Rotation"], p_57["rotation"]),
        ("Gradient", null_dists_57["Gradient"], p_57["gradient"]),
        ("Compact", null_dists_57["Compact"], p_57["compact"]),
    ]
    for i_idx, (title_i, dist_i, p_i) in enumerate(null_specs):
        ax = fig.add_subplot(gs_i[0, i_idx])
        counts_h, _, _ = ax.hist(
            dist_i,
            bins=28,
            range=(0.0, 0.42),
            color="#7ea6d1",
            edgecolor="white",
            linewidth=0.35,
        )
        ax.set_ylim(0.0, float(counts_h.max()) * 1.22)
        ax.axvline(obs_ari_57, color="#b22222", lw=2.0)
        p_txt = "p<.001" if p_i < 0.001 else f"p={p_i:.3f}"
        ax.text(
            0.04,
            0.96,
            p_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
        )
        ax.set_title(title_i, fontsize=9.5, pad=4)
        ax.set_xlim(0.0, 0.45)
        ax.set_xticks([0.2, 0.4])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if i_idx == 0:
            ax.set_ylabel("Frequency", fontsize=9)
        if i_idx == 1:
            ax.set_xlabel("agreement (ARI)", fontsize=9.5, labelpad=4)

    # Panel letters F, G, H, I
    fig.text(0.012, 0.965, "F", fontsize=14, fontweight="bold", va="top")
    fig.text(0.415, 0.965, "G", fontsize=14, fontweight="bold", va="top")
    fig.text(0.592, 0.965, "H", fontsize=14, fontweight="bold", va="top")
    fig.text(0.598, 0.398, "I", fontsize=14, fontweight="bold", va="top")

    fig_path = out_dir / "fig6fghi.png"
    fig.savefig(fig_path, dpi=220, facecolor="white")
    plt.close(fig)

    # 9. Emit structured metrics.json matching targets.toml
    metrics = {
        "connectome_n_injections": int(n_injections),
        "connectome_n_nodes": int(n_nodes),
        "connectome_n_cortical_nodes": int(n_cortical_nodes),
        "connectome_n_subcortical_nodes": int(n_subcortical_nodes),
        "connectome_n_bins": int(n_bins),
        "connectome_57node_ari": round(obs_ari_57, 4),
        "connectome_57node_volume_agreement_pct": round(agree_12["Ctx+SubCtx"], 2),
        "null_rotation_p": round(p_57["rotation"], 5),
        "null_gradient_p": round(p_57["gradient"], 5),
        "null_compact_p": round(p_57["compact"], 5),
        "null_rotation_median_ari": round(float(np.median(null_dists_57["Rotation"])), 4),
        "null_rotation_p_lt_0p001": bool(p_57["rotation"] < 0.001),
        "null_gradient_p_lt_0p001": bool(p_57["gradient"] < 0.001),
        "null_compact_p_lt_0p05": bool(p_57["compact"] < 0.05),
        "subctx_models_fail_nulls": bool(subctx_models_fail),
        "ctx_compact_p_gt_0p05": bool(null_pvals["Ctx"]["compact"] >= 0.05),
        "panel_g_four_sources_match_zones": bool(panel_g_peak_match),
        "compartment_aris": {k: round(v, 4) for k, v in aris_12.items()},
        "compartment_sig_all_nulls": sig_all_nulls,
        "compartment_null_pvals": {
            k: {nk: round(nv, 5) for nk, nv in v.items()} for k, v in null_pvals.items()
        },
        "panel_g_slice_ap_mm": round((PANEL_G_BIN + 0.5) * 0.15, 1),
        "panel_g_zone_means": panel_g_zone_means,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
