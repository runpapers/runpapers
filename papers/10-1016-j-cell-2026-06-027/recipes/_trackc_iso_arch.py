"""
Shared offline helper module for Track C recipes (Figures 5G-5H, 6A-6D, 7A-7D)
of Cohen et al., Cell 2026 (DOI: 10.1016/j.cell.2026.06.027).

All heavy scientific libraries are imported lazily inside functions so lightweight
recipes load fast and only pull what they need. Zero network calls; reads flat
$RP_DATA_DIR files only.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Palettes (calibrated against published PDF pages 9, 11, 13)
# ---------------------------------------------------------------------------
BREGMA_AP_25UM = 216
POSTERIOR_AP = 307  # Bregma -2.275 mm (exact AP for ISO Samples 5 & 6)
REP_SAMPLE = 5      # Representative AP=307 ISO posterior slice (Sample 5: 47,649 cells, 84.72% AP=307)

MAX_INTRON_BP = 2000

ARCH_COLORS = {
    "coding": "#3a6688",
    "noncoding": "#d57612",
    "utr_face": "#ffffff",
    "utr_edge": "#2f3a45",
    "intron": "#8d99a6",
    "tss": "#1a7344",
    "protein_bg": "#ccd1dc",
    "Copper Transporter": "#935648",
    "Transmembrane Region": "#ee7800",
    "Non Cytoplasmic Domain": "#f2989a",
    "Membrane Helix": "#ceb9da",
}

CCF_COLORS = {
    "chpl_red": "#e2060a",
    "CA1_blue": "#2c71a1",
    "CA23_orange": "#ee7800",
    "DG_green": "#239835",
}

ROWS_26 = [
    "Cortex IT excitatory",
    "Cortex non IT excitatory",
    "Subcortical plate & Amyg",
    "Olfactory Areas",
    "Hippocampus CA1",
    "Hippocampus CA2 CA3",
    "Hippocampus DG",
    "Thalamus",
    "Cholinergic TH",
    "Hypothalamus",
    "Midbrain",
    "Inhibitory Lamp5",
    "Inhibitory Pvalb",
    "Inhibitory Sst",
    "Inhibitory Vip",
    "Astrocytes",
    "Oligodendrocytes",
    "NFOLs",
    "OPCs",
    "Microglia",
    "Endothelial",
    "Pericytes",
    "SMCs",
    "VLMCs",
    "Ependymal",
    "Choroid Plexus",
]

EXACT_26_MAP = {
    "Cortex L2/3 IT": "Cortex IT excitatory",
    "Cortex L4/5 IT": "Cortex IT excitatory",
    "Cortex L5 IT": "Cortex IT excitatory",
    "Cortex L6 IT": "Cortex IT excitatory",
    "Cortex L2/3 RSP": "Cortex IT excitatory",
    "Cortex L4 RSP": "Cortex IT excitatory",
    "Cortex L5 ET": "Cortex non IT excitatory",
    "Cortex L5 NP": "Cortex non IT excitatory",
    "Cortex L6 CT": "Cortex non IT excitatory",
    "Cortex 6b": "Cortex non IT excitatory",
    "Cortex Subplate & Amygdalar Areas": "Subcortical plate & Amyg",
    "Cortex Olfactory Areas": "Olfactory Areas",
    "Hippocampus_CA1": "Hippocampus CA1",
    "Hippocampus_CA2-CA3": "Hippocampus CA2 CA3",
    "Hippocampus_DG": "Hippocampus DG",
    "Thalamus": "Thalamus",
    "Cholinergic_TH": "Cholinergic TH",
    "Hypothalamus": "Hypothalamus",
    "Midbrain": "Midbrain",
    "Inhibitory_Lamp5": "Inhibitory Lamp5",
    "Inhibitory_Pvalb": "Inhibitory Pvalb",
    "Inhibitory_Sst": "Inhibitory Sst",
    "Inhibitory_Vip": "Inhibitory Vip",
    "Astrocytes": "Astrocytes",
    "Oligodendrocytes": "Oligodendrocytes",
    "NFOLs": "NFOLs",
    "OPCs": "OPCs",
    "Microglia": "Microglia",
    "Endothelial": "Endothelial",
    "Pericytes": "Pericytes",
    "SMCs": "SMCs",
    "VLMCs": "VLMCs",
    "Ependymal": "Ependymal",
    "Choroid Plexus": "Choroid Plexus",
}


# ---------------------------------------------------------------------------
# Pure-Python NRRD & Allen CCFv3 Contours / Diagrams
# ---------------------------------------------------------------------------
def load_nrrd_pure(path: Path) -> np.ndarray:
    """Read gzip-compressed or raw NRRD volume without pynrrd."""
    raw = path.read_bytes()
    sep = raw.find(b"\n\n")
    hdr_txt = raw[:sep].decode("ascii", errors="ignore")
    body = raw[sep + 2:]
    hdr: dict[str, str] = {}
    for line in hdr_txt.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            hdr[k.strip()] = v.strip()
    sizes = [int(x) for x in hdr["sizes"].split()]
    if hdr.get("encoding", "raw").lower() in ("gzip", "gz"):
        body = gzip.decompress(body)
    dt_map = {
        "uint32": "<u4", "unsigned int": "<u4", "int32": "<i4",
        "uint16": "<u2", "int16": "<i2", "uint8": "u1",
    }
    dt = dt_map.get(hdr["type"].lower(), "<u4")
    if hdr.get("endian", "little").lower() == "big":
        dt = dt.replace("<", ">")
    return np.frombuffer(body, dtype=dt).reshape(sizes, order="F")


def load_structure_graph(sg_json: Path) -> dict[int, dict[str, Any]]:
    with open(sg_json) as fh:
        sg = json.load(fh)
    nodes: dict[int, dict[str, Any]] = {}

    def walk(node: dict[str, Any], path: list[str], id_path: list[int]) -> None:
        nid = int(node["id"])
        nodes[nid] = {
            "id": nid,
            "acronym": node["acronym"],
            "name": node["name"],
            "st_level": node.get("st_level"),
            "path": path + [node["acronym"]],
            "id_path": id_path + [nid],
        }
        for ch in node.get("children", []):
            walk(ch, path + [node["acronym"]], id_path + [nid])

    for root in sg["msg"]:
        walk(root, [], [])
    return nodes


def build_region_lut(uniq_ids: set[int], nodes: dict[int, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    lut: dict[int, int] = {0: 0}
    for vid in uniq_ids:
        if vid == 0:
            continue
        v = nodes.get(vid)
        if not v:
            lut[vid] = 0
            continue
        if "VS" in v["path"]:
            lut[vid] = vid
            continue
        if "aco" in v["path"]:
            lut[vid] = 900
            continue
        if "fiber tracts" in v["path"]:
            lut[vid] = 1009
            continue
        assigned = v["id_path"][0]
        for a_id in v["id_path"]:
            lv = nodes[a_id].get("st_level")
            if lv is not None and lv <= 5:
                assigned = a_id
        lut[vid] = assigned
    keys = np.array(sorted(lut.keys()), dtype=np.uint32)
    vals = np.array([lut[int(k)] for k in keys], dtype=np.uint32)
    return keys, vals


def load_posterior_ccf(
    data_dir: Path,
    ap_index: int = POSTERIOR_AP,
    ml_start: int = 228,
    pad: int = 6,
) -> dict[str, Any]:
    """Load cropped right-hemisphere posterior CCFv3 slice (25 um grid) with both detailed & coarse macro masks."""
    vol = load_nrrd_pure(data_dir / "annotation_25.nrrd")
    nodes = load_structure_graph(data_dir / "structure_graph_1.json")
    sl_full = vol[ap_index, :, ml_start:]
    ys, xs = np.where(sl_full > 0)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(sl_full.shape[0], int(ys.max()) + pad)
    x0 = 0
    x1 = min(sl_full.shape[1], int(xs.max()) + pad)
    sl = sl_full[y0:y1, x0:x1].copy()
    uniq = set(np.unique(sl).tolist())
    keys, vals = build_region_lut(uniq, nodes)
    reg = vals[np.searchsorted(keys, sl)]

    # Build coarse 4-layer macro masks matching printed MERFISH map overlays (Figs 5G, 5H, 6A, 6D, 7A, 7C):
    # (1) outer brain hemisphere, (2) Isocortex, (3) Hippocampal formation outer shell, (4) ventricles/CP (VL+chpl, V3).
    iso_ids = {nid for nid in uniq if nid in nodes and "Isocortex" in nodes[nid]["path"]}
    hpf_ids = {nid for nid in uniq if nid in nodes and "HPF" in nodes[nid]["path"]}
    vs_ids = {nid for nid in uniq if nid in nodes and "VS" in nodes[nid]["path"]}
    coarse_masks = [
        (sl > 0).astype(float),
        np.isin(sl, list(iso_ids)).astype(float),
        np.isin(sl, list(hpf_ids)).astype(float),
        np.isin(sl, list(vs_ids)).astype(float),
    ]
    return {
        "sl_raw": sl,
        "reg": reg,
        "coarse_masks": coarse_masks,
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "ml_start": ml_start,
        "ap_index": ap_index,
    }


def draw_coarse_ccf_contours(
    ax: Any,
    ccf: dict[str, Any],
    color: str = "white",
    lw: float = 0.65,
    smooth_sigma: float = 0.85,
    zorder: int = 8,
) -> None:
    """Draw clean macro-region CCF outlines (brain silhouette, Isocortex, HPF outer border, ventricles/CP)."""
    from scipy.ndimage import binary_closing, gaussian_filter

    for idx, mask in enumerate(ccf["coarse_masks"]):
        if mask.sum() < 4:
            continue
        m_use = binary_closing(mask > 0.5, iterations=1).astype(float) if idx in (1, 2) else mask
        sm = gaussian_filter(m_use, sigma=smooth_sigma)
        ax.contour(sm, levels=[0.5], colors=[color], linewidths=lw, zorder=zorder)


def draw_smooth_region_contours(
    ax: Any,
    region_slice: np.ndarray,
    color: str = "#111111",
    lw: float = 0.65,
    smooth_sigma: float = 0.75,
    zorder: int = 5,
) -> None:
    from scipy.ndimage import gaussian_filter

    for rid in np.unique(region_slice):
        if rid == 0:
            continue
        mask = (region_slice == rid).astype(float)
        if mask.sum() < 4:
            continue
        sm = gaussian_filter(mask, sigma=smooth_sigma)
        ax.contour(sm, levels=[0.5], colors=[color], linewidths=lw, zorder=zorder)


def extract_hippocampus_ribbons_polished(sl_right: np.ndarray) -> dict[str, np.ndarray]:
    """
    Polished Figure 7C hippocampal ribbons on AP=307 right hemisphere:
      - Blue CA1: clean smooth dorsal arch with medial subicular hook trimmed;
      - Orange CA2/3: stopped ~25% higher above the ventral pole with rounded tip;
      - Green DG: solid dorsal DG-sg ribbon.
    """
    from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, label

    dg_sg = sl_right == 632
    ca1 = sl_right == 382
    ca23 = (sl_right == 423) | (sl_right == 463)
    hip_all = ca1 | ca23 | dg_sg | (sl_right == 10703) | (sl_right == 10704)

    ca_union = binary_closing(ca1 | ca23, iterations=1)
    d_outer = distance_transform_edt(hip_all)
    d_ca = distance_transform_edt(ca_union)

    yy, xx = np.indices(sl_right.shape)
    # Trim medial subicular downward hook on blue CA1 cleanly
    ca1_ribbon = ca1 & (d_outer >= 3.2) & (d_outer <= 7.2) & (d_ca >= 2.0)
    ca1_ribbon &= ~((xx < 54) & (yy > 76))
    ca1_ribbon &= (xx >= 28)

    # Stop orange CA2/3 ~25% higher above the ventral pole (matching PDF Fig 7C 1:1)
    ca23_raw = ca23 & (d_outer >= 3.4) & (d_outer <= 11.4) & (d_ca >= 2.0)
    ys_23 = np.where(ca23_raw)[0]
    if len(ys_23) > 0:
        y_top, y_bot = int(ys_23.min()), int(ys_23.max())
        y_cut = int(round(y_top + 0.74 * (y_bot - y_top)))
        ca23_ribbon = ca23_raw & (yy <= y_cut)
    else:
        ca23_ribbon = ca23_raw

    def largest_cc(m: np.ndarray) -> np.ndarray:
        lb, n = label(m)
        if n == 0:
            return m
        sz = np.bincount(lb.ravel())
        sz[0] = 0
        return lb == int(np.argmax(sz))

    dg_clean = binary_fill_holes(binary_closing(largest_cc(dg_sg), iterations=2))
    return {
        "CA1": binary_closing(largest_cc(ca1_ribbon), iterations=1),
        "CA23": binary_closing(largest_cc(ca23_ribbon), iterations=1),
        "DG": dg_clean,
    }


def draw_fig7a_ccf_diagram(ax: Any, data_dir: Path) -> dict[str, Any]:
    """Draw Figure 7A Choroid Plexus Allen CCFv3 black-framed reference diagram."""
    from matplotlib.patches import Rectangle
    from scipy.ndimage import gaussian_filter

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=218, pad=8)
    sl, reg = ccf["sl_raw"], ccf["reg"]
    H, W = sl.shape
    xx = np.arange(W)[None, :]
    chpl_vent = (sl == 108) & (xx > 65)
    chpl_sm = gaussian_filter(chpl_vent.astype(float), sigma=0.7)

    cy, cx = np.where(chpl_vent)
    zx0 = max(int(cx.min()) - 26, int(W * 0.42))
    zx1 = min(int(cx.max()) + 20, int(W * 0.88))
    zy0 = max(int(cy.min()) - 24, int(H * 0.56))
    zy1 = min(int(cy.max()) + 22, int(H * 0.87))

    ax.set_facecolor("white")
    ax.contourf(chpl_sm, levels=[0.45, 2.0], colors=[CCF_COLORS["chpl_red"]], zorder=3)
    draw_smooth_region_contours(ax, reg, color="#111111", lw=0.85, smooth_sigma=0.75, zorder=5)
    ax.add_patch(Rectangle(
        (zx0, zy0), zx1 - zx0, zy1 - zy0,
        fill=False, edgecolor="#111111", linewidth=2.4, zorder=10,
    ))
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.4)
    ax.set_title("Choroid Plexus", fontsize=11.0, fontweight="bold", pad=5, color="#111111")
    return {"ventral_chpl_voxels": int(chpl_vent.sum()), "ap_index": POSTERIOR_AP}


def draw_fig7c_ccf_diagram(ax: Any, data_dir: Path) -> dict[str, Any]:
    """Draw Figure 7C Hippocampus Allen CCFv3 black-framed reference diagram (polished ribbons)."""
    from matplotlib.patches import Patch
    from scipy.ndimage import gaussian_filter

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=218, pad=8)
    sl, reg = ccf["sl_raw"], ccf["reg"]
    H, W = sl.shape
    sl_right = sl.copy()
    sl_right[:, :10] = 0
    ribbons = extract_hippocampus_ribbons_polished(sl_right)

    ax.set_facecolor("white")
    draw_smooth_region_contours(ax, reg, color="#111111", lw=0.80, smooth_sigma=0.75, zorder=3)
    for key_r, col in [
        ("CA1", CCF_COLORS["CA1_blue"]),
        ("CA23", CCF_COLORS["CA23_orange"]),
        ("DG", CCF_COLORS["DG_green"]),
    ]:
        sm = gaussian_filter(ribbons[key_r].astype(float), sigma=0.75)
        ax.contourf(sm, levels=[0.40, 2.0], colors=[col], zorder=6)

    leg_handles = [
        Patch(facecolor=CCF_COLORS["CA1_blue"], edgecolor="none", label="CA1"),
        Patch(facecolor=CCF_COLORS["CA23_orange"], edgecolor="none", label="CA2/3"),
        Patch(facecolor=CCF_COLORS["DG_green"], edgecolor="none", label="DG"),
    ]
    ax.legend(
        handles=leg_handles, loc="lower right", frameon=True,
        facecolor="white", framealpha=0.92, edgecolor="none",
        fontsize=8.8, handlelength=1.4, handleheight=0.75, borderpad=0.25,
    )
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.4)
    ax.set_title("Hippocampus", fontsize=11.0, fontweight="bold", pad=5, color="#111111")
    return {
        "CA1_voxels": int(ribbons["CA1"].sum()),
        "CA23_voxels": int(ribbons["CA23"].sum()),
        "DG_voxels": int(ribbons["DG"].sum()),
        "ap_index": POSTERIOR_AP,
    }


# ---------------------------------------------------------------------------
# Ensembl GRCm38.102 Transcript Architecture & Slc31a1 Protein Domains
# ---------------------------------------------------------------------------
def subtract_intervals(exons: list[list[int]], cds: list[list[int]]) -> list[list[int]]:
    if not cds:
        return []
    utrs: list[list[int]] = []
    for es, ee in exons:
        cur = [[es, ee]]
        for cs, ce in cds:
            nxt = []
            for a, b in cur:
                if ce < a or cs > b:
                    nxt.append([a, b])
                else:
                    if a < cs:
                        nxt.append([a, cs - 1])
                    if b > ce:
                        nxt.append([ce + 1, b])
            cur = nxt
        utrs.extend(cur)
    return utrs


def extract_gtf_transcripts(gtf_gz: Path, target_names: set[str]) -> dict[str, dict[str, Any]]:
    """Stream-extract requested transcripts by transcript_name from Mus_musculus.GRCm38.102.gtf.gz."""
    tname_re = re.compile(r'transcript_name "([^"]+)"')
    attr_re = re.compile(r'(\w+) "([^"]+)"')
    by_name: dict[str, dict[str, Any]] = {}
    with gzip.open(gtf_gz, "rt") as fh:
        for line in fh:
            if line.startswith("#") or "transcript_name" not in line:
                continue
            m = tname_re.search(line)
            if not m:
                continue
            tn = m.group(1)
            if tn not in target_names:
                continue
            parts = line.rstrip("\n").split("\t")
            ftype = parts[2]
            if ftype not in ("transcript", "exon", "CDS"):
                continue
            attrs = dict(attr_re.findall(parts[8]))
            rec = by_name.setdefault(tn, {
                "transcript_id": attrs.get("transcript_id", ""),
                "transcript_name": tn,
                "gene_name": attrs.get("gene_name", ""),
                "biotype": attrs.get("transcript_biotype", ""),
                "protein_id": None,
                "chrom": parts[0],
                "strand": parts[6],
                "exons": [],
                "cds": [],
            })
            s, e = int(parts[3]), int(parts[4])
            if ftype == "exon":
                rec["exons"].append([s, e])
            elif ftype == "CDS":
                rec["cds"].append([s, e])
                if attrs.get("protein_id"):
                    rec["protein_id"] = attrs["protein_id"]

    for rec in by_name.values():
        rec["exons"].sort()
        rec["cds"].sort()
        rec["is_coding_style"] = len(rec["cds"]) > 0
        cds_bp = sum(e - s + 1 for s, e in rec["cds"])
        # GTF CDS excludes stop codon (exact protein_length_aa = cds_bp // 3)
        rec["protein_length_aa"] = cds_bp // 3 if cds_bp > 0 else 0
    return by_name


def filter_slc31a1_domains(raw_features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep_types = {"Phobius", "TMHMM", "PANTHER", "Pfam"}
    candidates = []
    for f in raw_features:
        ftype = f.get("type", "")
        if ftype not in keep_types:
            continue
        fid = f.get("id", "")
        s, e = int(f["start"]), int(f["end"])
        if ftype == "Phobius" and fid == "TRANSMEMBRANE":
            label, priority = "Transmembrane Region", 3
        elif ftype == "Phobius" and fid == "NON_CYTOPLASMIC_DOMAIN":
            label, priority = "Non Cytoplasmic Domain", 4
        elif ftype == "TMHMM" and fid == "TMhelix":
            label, priority = "Membrane Helix", 2
        elif ftype in ("PANTHER", "Pfam") and f.get("interpro") == "IPR007274":
            label, priority = "Copper Transporter", 1
        elif ftype == "Phobius" and fid == "CYTOPLASMIC_DOMAIN":
            label, priority = "Copper Transporter", 0
        else:
            continue
        candidates.append({
            "start": s, "end": e, "label": label,
            "source_type": ftype, "source_id": fid, "priority": priority,
        })

    phobius_tms = [c for c in candidates if c["source_type"] == "Phobius" and c["source_id"] == "TRANSMEMBRANE"]
    retained = []
    for c in candidates:
        if c["source_type"] == "TMHMM":
            redundant = False
            for p in phobius_tms:
                ov = max(0, min(c["end"], p["end"]) - max(c["start"], p["start"]) + 1)
                un = max(c["end"], p["end"]) - min(c["start"], p["start"]) + 1
                if un > 0 and (ov / un) >= 0.65:
                    redundant = True
                    break
            if redundant:
                continue
        retained.append(c)

    base = [c for c in retained if c["label"] == "Copper Transporter"]
    topo = sorted([c for c in retained if c["label"] != "Copper Transporter"], key=lambda x: (x["start"], x["end"]))
    return base + topo


def load_slc31a1_protein_domains(tx_by_name: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    from _slc31a1_domains import SLC31A1_PROTEIN_FEATURES

    out = {}
    for tn, pid in [("Slc31a1-201", "ENSMUSP00000081574"), ("Slc31a1-202", "ENSMUSP00000112822")]:
        feats = SLC31A1_PROTEIN_FEATURES[pid]
        rec = tx_by_name[tn]
        plen = int(rec["protein_length_aa"])
        out[rec["transcript_id"]] = {
            "transcript_name": tn,
            "protein_id": pid,
            "protein_length_aa": plen,
            "retained_domains": filter_slc31a1_domains(feats),
        }
    return out


def build_compressed_axis(tx_list: list[dict[str, Any]], max_intron_bp: int = MAX_INTRON_BP):
    all_exons = sorted([tuple(e) for tx in tx_list for e in tx["exons"]])
    merged: list[list[int]] = []
    for s, e in all_exons:
        if not merged or s > merged[-1][1] + 1:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    segments: list[tuple[float, float, float, float]] = []
    cursor = 0.0
    for i, (es, ee) in enumerate(merged):
        elen = float(ee - es + 1)
        segments.append((float(es), float(ee), cursor, cursor + elen))
        cursor += elen
        if i + 1 < len(merged):
            gs = float(ee)
            ge = float(merged[i + 1][0])
            glen = max(1.0, ge - gs - 1.0)
            clen = min(glen, float(max_intron_bp))
            segments.append((gs, ge, cursor, cursor + clen))
            cursor += clen

    def map_coord(g: float) -> float:
        for gs, ge, ds, de in segments:
            if gs <= g <= ge:
                return ds if ge == gs else ds + (g - gs) / (ge - gs) * (de - ds)
        return 0.0 if g < segments[0][0] else cursor

    return map_coord, max(cursor, 1.0)


def draw_gene_schematic(
    ax: Any,
    tx_list: list[dict[str, Any]],
    protein_domains: dict[str, dict[str, Any]] | None = None,
    max_intron_bp: int = MAX_INTRON_BP,
    annotate_mef2c: bool = False,
    annotate_tafa1: bool = False,
    label_fontsize: float = 8.0,
) -> None:
    from matplotlib.patches import Rectangle

    map_coord, total_x = build_compressed_axis(tx_list, max_intron_bp=max_intron_bp)
    strand = tx_list[0]["strand"]
    has_domains = protein_domains is not None and any(tx["transcript_id"] in protein_domains for tx in tx_list)

    rows: list[tuple[str, dict[str, Any], float]] = []
    y = 0.0
    step_tx = 1.25 if annotate_tafa1 else 1.0
    step_dom = 0.72
    for tx in tx_list:
        rows.append(("tx", tx, y))
        if has_domains and tx["transcript_id"] in protein_domains:
            y -= step_dom
            rows.append(("dom", tx, y))
        y -= step_tx

    y_min = y + step_tx - 0.55
    y_max = 0.80
    if annotate_tafa1:
        y_min -= 0.48
    if has_domains:
        y_min -= 0.12

    box_h = 0.34
    min_ex_w = total_x * 0.008

    for kind, tx, ry in rows:
        short_lab = tx["transcript_name"].rsplit("-", 1)[-1]
        if kind == "tx":
            lab_x = -total_x * (0.11 if (annotate_mef2c or annotate_tafa1) else 0.03)
            ax.text(
                lab_x, ry, short_lab,
                ha="right", va="center", fontsize=label_fontsize, color="#111111",
            )
            x_left = map_coord(tx["exons"][0][0])
            x_right = map_coord(tx["exons"][-1][1])
            ax.plot([x_left, x_right], [ry, ry], color=ARCH_COLORS["intron"], lw=1.0, zorder=1)

            if tx["is_coding_style"]:
                for us, ue in subtract_intervals(tx["exons"], tx["cds"]):
                    x0, x1 = map_coord(us), map_coord(ue)
                    w = max(x1 - x0, min_ex_w * 0.7)
                    ax.add_patch(Rectangle(
                        (x0, ry - box_h / 2), w, box_h,
                        facecolor=ARCH_COLORS["utr_face"], edgecolor=ARCH_COLORS["utr_edge"],
                        lw=0.85, zorder=2,
                    ))
                for cs, ce in tx["cds"]:
                    x0, x1 = map_coord(cs), map_coord(ce)
                    w = max(x1 - x0, min_ex_w)
                    ax.add_patch(Rectangle(
                        (x0, ry - box_h / 2), w, box_h,
                        facecolor=ARCH_COLORS["coding"], edgecolor=ARCH_COLORS["coding"],
                        lw=0.35, zorder=3,
                    ))
            else:
                for es, ee in tx["exons"]:
                    x0, x1 = map_coord(es), map_coord(ee)
                    w = max(x1 - x0, min_ex_w)
                    ax.add_patch(Rectangle(
                        (x0, ry - box_h / 2), w, box_h,
                        facecolor=ARCH_COLORS["noncoding"], edgecolor=ARCH_COLORS["noncoding"],
                        lw=0.35, zorder=3,
                    ))

            tss_x = x_left if strand == "+" else x_right
            stem_y0 = ry + box_h / 2 + 0.02
            stem_y1 = ry + box_h / 2 + 0.30
            arrow_len = total_x * 0.075
            dx = arrow_len if strand == "+" else -arrow_len
            ax.plot([tss_x, tss_x], [stem_y0, stem_y1], color=ARCH_COLORS["tss"], lw=1.0, zorder=5)
            ax.annotate(
                "", xy=(tss_x + dx, stem_y1), xytext=(tss_x, stem_y1),
                arrowprops=dict(arrowstyle="-|>", color=ARCH_COLORS["tss"], lw=1.0, mutation_scale=7.5),
                zorder=5,
            )
            if annotate_mef2c or annotate_tafa1:
                ax.text(
                    tss_x - total_x * 0.014, ry + 0.06, "TSS",
                    ha="right", va="center", fontsize=6.6, color=ARCH_COLORS["tss"], fontweight="bold",
                )
        else:
            dinfo = protein_domains[tx["transcript_id"]]
            plen = float(dinfo["protein_length_aa"])
            bar_h = 0.28
            ax.add_patch(Rectangle(
                (0.0, ry - bar_h / 2), total_x, bar_h,
                facecolor=ARCH_COLORS["protein_bg"], edgecolor="none", zorder=1,
            ))
            for idx_d, dom in enumerate(dinfo["retained_domains"]):
                x0 = (dom["start"] / plen) * total_x
                x1 = (dom["end"] / plen) * total_x
                ax.add_patch(Rectangle(
                    (x0, ry - bar_h / 2), max(x1 - x0, total_x * 0.004), bar_h,
                    facecolor=ARCH_COLORS[dom["label"]], edgecolor="none", zorder=2 + idx_d * 0.05,
                ))

    if annotate_tafa1:
        # Label 5' UTR and 3' UTR directly beneath BOTH Tafa1-201 and Tafa1-202 tracks (matching Fig 7C)
        for kind, tx, ry in rows:
            if kind != "tx":
                continue
            utrs = subtract_intervals(tx["exons"], tx["cds"])
            if utrs:
                u5_s, u5_e = utrs[0]
                u3_s, u3_e = utrs[-1]
                x5 = 0.5 * (map_coord(u5_s) + map_coord(u5_e))
                x3 = 0.5 * (map_coord(u3_s) + map_coord(u3_e))
                ax.text(x5, ry - box_h / 2 - 0.10, "5' UTR", ha="center", va="top", fontsize=6.6, color="#222222")
                ax.text(x3, ry - box_h / 2 - 0.10, "3' UTR", ha="center", va="top", fontsize=6.6, color="#222222")

    left_pad = 0.24 if (annotate_mef2c or annotate_tafa1) else 0.14
    ax.set_xlim(-total_x * left_pad, total_x * 1.04)
    ax.set_ylim(y_min, y_max)
    ax.axis("off")


# ---------------------------------------------------------------------------
# Allen Mouse Brain Atlas Coronal ISH Right-Hemisphere Cropping
# ---------------------------------------------------------------------------
def crop_allen_ish_right_hemi(jpg_path: Path) -> np.ndarray:
    """Load Allen ISH ds=4 JPEG, crop whole brain cleanly, return unflipped right hemisphere RGB."""
    from PIL import Image
    from scipy.ndimage import binary_closing, binary_fill_holes, label

    im = np.asarray(Image.open(jpg_path).convert("RGB"))
    gray = im.mean(axis=2)
    # Robust tissue mask (tissue is darker than white slide background)
    bg = float(np.percentile(gray, 96))
    mask = gray < (bg - 12.0)
    mask = binary_closing(mask, iterations=4)
    mask = binary_fill_holes(mask)
    lb, n = label(mask)
    if n > 0:
        sz = np.bincount(lb.ravel())
        sz[0] = 0
        mask = lb == int(np.argmax(sz))
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - 4)
    y1 = min(im.shape[0], int(ys.max()) + 4)
    x0 = max(0, int(xs.min()) - 4)
    x1 = min(im.shape[1], int(xs.max()) + 4)
    mid = (x0 + x1) // 2
    # Right hemisphere (unflipped)
    rh = im[y0:y1, mid:x1].copy()
    # Gentle warm-purple neutral contrast matching published PDF Allen ISH panels
    rh_f = rh.astype(np.float32)
    lo = float(np.percentile(rh_f, 1.5))
    hi = float(np.percentile(rh_f, 97.5))
    if hi > lo + 5.0:
        rh_f = np.clip((rh_f - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return rh_f.astype(np.uint8)


# ---------------------------------------------------------------------------
# Fast H5AD & Parquet Streaming Readers
# ---------------------------------------------------------------------------
def _read_h5_col(grp: Any) -> np.ndarray:
    import h5py

    if isinstance(grp, h5py.Group) and "categories" in grp and "codes" in grp:
        cats = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in grp["categories"][:]]
        codes = grp["codes"][:]
        return np.array([cats[c] if c >= 0 else "" for c in codes], dtype=object)
    arr = grp[:]
    if arr.dtype.kind in ("S", "O"):
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
    return arr


def load_iso_codebook3(data_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    import pandas as pd

    cb3 = pd.read_excel(data_dir / "1-s2.0-S0092867426007476-mmc2.xlsx", sheet_name="ISO_Codebook_3")
    name_to_ens: dict[str, str] = {}
    ens_to_name: dict[str, str] = {}
    for _, r in cb3.iterrows():
        tid = str(r.iloc[0]).strip()
        tn = str(r["transcript_name"]).strip()
        if tid.startswith("ENSMUST") and tn and tn != "nan":
            name_to_ens[tn] = tid
            ens_to_name[tid] = tn
    return name_to_ens, ens_to_name


def load_binned_iso_columns(
    h5ad_path: Path,
    target_tids: list[str],
    sample_id: int | None = REP_SAMPLE,
) -> dict[str, Any]:
    """O(1) LUT CSR streaming extraction of target_tids from binned_ISO_ccf.h5ad."""
    import h5py

    with h5py.File(h5ad_path, "r") as f:
        var_key = f["var"].attrs.get("_index", "_index")
        var_names = _read_h5_col(f["var"][var_key])
        sample_arr = np.array([int(float(str(x))) for x in _read_h5_col(f["obs"]["sample"])], dtype=np.int64)
        spatial_all = f["obsm"]["spatial"][:].astype(np.float32)

        v2c = {v: i for i, v in enumerate(var_names)}
        col_lut = np.full(len(var_names), -1, dtype=np.int16)
        for j, tid in enumerate(target_tids):
            col_lut[v2c[tid]] = j

        indptr = f["X"]["indptr"][:]
        indices_ds = f["X"]["indices"]
        data_ds = f["X"]["data"]

        if sample_id is not None:
            keep_rows = np.where(sample_arr == sample_id)[0]
            r_start, r_end = int(keep_rows[0]), int(keep_rows[-1]) + 1
            sub_mask = sample_arr[r_start:r_end] == sample_id
        else:
            r_start, r_end = 0, len(sample_arr)
            sub_mask = np.ones(len(sample_arr), dtype=bool)

        counts_sub = np.zeros((r_end - r_start, len(target_tids)), dtype=np.float32)
        chunk = 20000
        for r0 in range(r_start, r_end, chunk):
            r1 = min(r_end, r0 + chunk)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p1 == p0:
                continue
            ci = indices_ds[p0:p1]
            mc = col_lut[ci]
            hit = mc >= 0
            if not np.any(hit):
                continue
            dv = data_ds[p0:p1][hit]
            rl = np.diff(indptr[r0:r1 + 1])
            rr = np.repeat(np.arange(r0 - r_start, r1 - r_start, dtype=np.int32), rl)[hit]
            counts_sub[rr, mc[hit]] = dv

        counts = counts_sub[sub_mask]
        spatial = spatial_all[r_start:r_end][sub_mask]
        samples_out = sample_arr[r_start:r_end][sub_mask]
    return {
        "counts": counts,
        "spatial_um": spatial,
        "sample": samples_out,
        "n_bins": int(len(counts)),
        "tids": list(target_tids),
    }


def load_cellxgene_iso_columns(
    h5ad_path: Path,
    target_tids: list[str] | None = None,
) -> tuple[Any, np.ndarray | None]:
    """Load obs metadata and optional target_tids count columns from cellxgene_ISO_labels.h5ad."""
    import h5py
    import pandas as pd

    with h5py.File(h5ad_path, "r") as f:
        obs = pd.DataFrame()
        for k in ["cell_label", "sample", "global_x", "global_y", "ccf_z", "ccf_y", "volume"]:
            if k in f["obs"]:
                obs[k] = _read_h5_col(f["obs"][k])
        obs["sample"] = np.array([int(float(str(x))) for x in obs["sample"]], dtype=np.int64)
        for c in ["global_x", "global_y", "ccf_z", "ccf_y", "volume"]:
            if c in obs.columns:
                obs[c] = obs[c].astype(np.float64)

        if not target_tids:
            return obs, None

        var_key = f["var"].attrs.get("_index", "_index")
        var_names = _read_h5_col(f["var"][var_key])
        v2c = {v: i for i, v in enumerate(var_names)}
        col_lut = np.full(len(var_names), -1, dtype=np.int16)
        for j, tid in enumerate(target_tids):
            col_lut[v2c[tid]] = j

        indptr = f["X"]["indptr"][:]
        indices = f["X"]["indices"][:]
        data = f["X"]["data"][:]
        mc = col_lut[indices]
        hit = mc >= 0
        rl = np.diff(indptr)
        rr = np.repeat(np.arange(len(obs), dtype=np.int32), rl)
        X_sub = np.zeros((len(obs), len(target_tids)), dtype=np.float64)
        X_sub[rr[hit], mc[hit]] = data[hit]
    return obs, X_sub


def load_raw_barcodes_iso_subset(parquet_path: Path, target_tids: list[str]) -> dict[int, dict[str, np.ndarray]]:
    """Row-group filtered PyArrow read of target ISO_Codebook_3 transcripts across Samples 5, 6, 7."""
    import pandas as pd
    import pyarrow.parquet as pq

    tid_map = {tid: i for i, tid in enumerate(target_tids)}
    pf = pq.ParquetFile(parquet_path)
    chunks = []
    for rg in range(pf.num_row_groups):
        st = pf.metadata.row_group(rg).column(3).statistics
        if st and st.has_min_max and ("ISO_Codebook_3" < str(st.min) or "ISO_Codebook_3" > str(st.max)):
            continue
        df_rg = pf.read_row_group(
            rg, columns=["global_x", "global_y", "codebook", "gene", "ccf_z", "ccf_y", "sample"]
        ).to_pandas()
        df_rg = df_rg[(df_rg["codebook"] == "ISO_Codebook_3") & (df_rg["gene"].isin(tid_map))]
        if len(df_rg) > 0:
            chunks.append(df_rg[["global_x", "global_y", "gene", "ccf_z", "ccf_y", "sample"]])
    raw = pd.concat(chunks, ignore_index=True)
    by_s: dict[int, dict[str, np.ndarray]] = {}
    for s in [5, 6, 7]:
        sub = raw[raw["sample"] == s]
        by_s[s] = {
            "gx": sub["global_x"].to_numpy(dtype=np.float64),
            "gy": sub["global_y"].to_numpy(dtype=np.float64),
            "cx": sub["ccf_z"].to_numpy(dtype=np.float64) * 10.0,
            "cy": sub["ccf_y"].to_numpy(dtype=np.float64) * 10.0,
            "gidx": np.array([tid_map[g] for g in sub["gene"]], dtype=np.int32),
        }
    return by_s


# ---------------------------------------------------------------------------
# Spatial Map Rasterizer & Renderer (5G/5H single-hue & 6A/6D/7A/7C viridis)
# ---------------------------------------------------------------------------
def rasterize_isoform_grid(
    spatial_um: np.ndarray,
    values: np.ndarray,
    ccf: dict[str, Any],
    sigma: float = 1.25,
) -> np.ndarray:
    """Rasterize 25 um spatial bins onto AP=307 cropped CCF grid and apply Gaussian smoothing."""
    from scipy.ndimage import gaussian_filter

    sl = ccf["sl_raw"]
    H, W = sl.shape
    ix = np.round(spatial_um[:, 0] / 25.0).astype(int) - ccf["ml_start"] - ccf["x0"]
    iy = np.round(spatial_um[:, 1] / 25.0).astype(int) - ccf["y0"]
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    grid = np.zeros((H, W), dtype=np.float32)
    np.add.at(grid, (iy[ok], ix[ok]), values[ok].astype(np.float32))
    if sigma > 0:
        grid = gaussian_filter(grid, sigma=sigma)
    return grid


def render_spatial_map(
    ax: Any,
    grid: np.ndarray,
    ccf: dict[str, Any],
    vmax: float,
    cmap_name: str = "viridis",
    contour_color: str = "white",
    contour_lw: float = 0.62,
    title: str = "",
    title_fontsize: float = 9.0,
    left_label: str | None = None,
    gamma: float = 1.0,
    coarse_contours: bool = True,
) -> None:
    """Render clipped AP=307 hemisphere spatial map with crisp Allen CCFv3 contour overlay."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, PowerNorm

    sl, reg = ccf["sl_raw"], ccf["reg"]
    H, W = sl.shape
    masked = np.where(sl > 0, grid, np.nan)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="white")
    vmax_safe = max(vmax, 1e-6)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax_safe, clip=True) if gamma != 1.0 else Normalize(vmin=0.0, vmax=vmax_safe, clip=True)

    ax.set_facecolor("white")
    ax.imshow(masked, cmap=cmap, norm=norm, origin="upper", interpolation="bilinear", zorder=1)
    if coarse_contours:
        draw_coarse_ccf_contours(ax, ccf, color=contour_color, lw=contour_lw, smooth_sigma=0.85, zorder=5)
    else:
        draw_smooth_region_contours(ax, reg, color=contour_color, lw=contour_lw, smooth_sigma=0.75, zorder=5)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=title_fontsize, pad=3, color="#111111")
    if left_label:
        ax.set_ylabel(left_label, fontsize=title_fontsize, color="#111111", labelpad=2)


def load_cellxgene_iso_sample(
    h5ad_path: Path,
    target_tids: list[str],
    sample_id: int = REP_SAMPLE,
) -> dict[str, Any]:
    """Load single-cell CCF (um) coordinates and raw counts for target_tids in one ISO posterior slice."""
    obs, X_sub = load_cellxgene_iso_columns(h5ad_path, target_tids)
    sm = obs["sample"].to_numpy() == sample_id
    spatial_um = np.column_stack([
        obs.loc[sm, "ccf_z"].to_numpy(dtype=np.float32),
        obs.loc[sm, "ccf_y"].to_numpy(dtype=np.float32),
    ])
    return {
        "counts": X_sub[sm].astype(np.float32),
        "spatial_um": spatial_um,
        "n_cells": int(sm.sum()),
        "tids": list(target_tids),
    }


def render_cell_scatter_map(
    ax: Any,
    spatial_um: np.ndarray,
    values: np.ndarray,
    ccf: dict[str, Any],
    vmax: float,
    cmap_name: str = "viridis",
    contour_color: str = "white",
    contour_lw: float = 0.60,
    dark_bg: bool = True,
    dot_size: float = 2.6,
    title: str = "",
    title_fontsize: float = 9.0,
    left_label: str | None = None,
    gamma: float = 1.0,
) -> None:
    """
    Render discrete single-cell spatial scatter map clipped to AP=307 CCF hemisphere
    with coarse macro-region CCF outlines. Positive cells are sorted ascending so high-expression
    cells render cleanly on top of background/low cells.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, PowerNorm

    sl = ccf["sl_raw"]
    H, W = sl.shape
    cx = spatial_um[:, 0] / 25.0 - float(ccf["ml_start"] + ccf["x0"])
    cy = spatial_um[:, 1] / 25.0 - float(ccf["y0"])
    ix = np.clip(np.round(cx).astype(int), 0, W - 1)
    iy = np.clip(np.round(cy).astype(int), 0, H - 1)
    in_brain = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H) & (sl[iy, ix] > 0)

    cmap = plt.get_cmap(cmap_name)
    vmax_safe = max(float(vmax), 1e-6)
    norm = (
        PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax_safe, clip=True)
        if gamma != 1.0
        else Normalize(vmin=0.0, vmax=vmax_safe, clip=True)
    )

    ax.set_facecolor("white")
    if dark_bg:
        # Fill interior of AP=307 hemisphere with exact zero-color of viridis (#440154), pure white outside
        bg_rgba = np.ones((H, W, 4), dtype=np.float32)
        zcol = cmap(0.0)
        bg_rgba[sl > 0, :3] = zcol[:3]
        bg_rgba[sl > 0, 3] = 1.0
        ax.imshow(bg_rgba, origin="upper", interpolation="nearest", zorder=1)
        pos = in_brain & (values > 0)
    else:
        pos = in_brain & (values > 0)

    if np.any(pos):
        px, py, pv = cx[pos], cy[pos], values[pos]
        order = np.argsort(pv, kind="mergesort")
        ax.scatter(
            px[order], py[order], c=pv[order],
            cmap=cmap, norm=norm, s=dot_size,
            marker="o", linewidths=0, edgecolors="none",
            alpha=0.95, rasterized=True, zorder=4,
        )

    draw_coarse_ccf_contours(ax, ccf, color=contour_color, lw=contour_lw, smooth_sigma=0.85, zorder=8)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=title_fontsize, pad=3, color="#111111")
    if left_label:
        ax.set_ylabel(left_label, fontsize=title_fontsize, color="#111111", labelpad=2)


def get_tss_legend_handler():
    """Custom Matplotlib legend handler drawing a crisp green bent TSS arrow."""
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    class HandlerTSS(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            x0 = xdescent + width * 0.15
            x1 = xdescent + width * 0.92
            y0 = ydescent + height * 0.10
            y1 = ydescent + height * 0.78
            stem = Line2D([x0, x0], [y0, y1], color=ARCH_COLORS["tss"], lw=1.4, transform=trans)
            arr = FancyArrowPatch(
                (x0, y1), (x1, y1),
                arrowstyle="-|>", mutation_scale=9.0,
                color=ARCH_COLORS["tss"], lw=1.4, transform=trans,
            )
            return [stem, arr]

    return HandlerTSS()


def get_fig6bc_cmap():
    """Return the exact 5-stop diverging colormap matching published Figures 6B and 6C."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "cell_log2_enr",
        [
            (0.00, "#1c184f"),
            (0.25, "#424a94"),
            (0.50, "#ffffff"),
            (0.75, "#e3201b"),
            (1.00, "#8c100a"),
        ],
    )


# ---------------------------------------------------------------------------
# 2D Alpha Shape & Fast Point-in-Polygon (Figures 7B & 7D)
# ---------------------------------------------------------------------------
def alpha_shape_polygon(pts: np.ndarray, alpha_radius: float):
    """Build 2D alpha shape polygon via Delaunay circumradius filtering."""
    from scipy.spatial import Delaunay
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import unary_union

    if len(pts) < 4 or alpha_radius >= 1e8:
        return MultiPoint(pts).convex_hull
    tri = Delaunay(pts)
    simplices = tri.simplices
    pa, pb, pc = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    a = np.linalg.norm(pb - pc, axis=1)
    b = np.linalg.norm(pa - pc, axis=1)
    c = np.linalg.norm(pa - pb, axis=1)
    s = 0.5 * (a + b + c)
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        circum_r = (a * b * c) / (4.0 * area)
    keep = (area > 1e-9) & (circum_r <= alpha_radius)
    if not np.any(keep):
        return MultiPoint(pts).convex_hull
    return unary_union([Polygon(pts[idx]) for idx in simplices[keep]])


def fast_contains(poly: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from shapely import contains_xy

    minx, miny, maxx, maxy = poly.bounds
    in_bb = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
    out = np.zeros(len(x), dtype=bool)
    if np.any(in_bb):
        out[in_bb] = contains_xy(poly, x[in_bb], y[in_bb])
    return out


def compute_fig6bc_enrichment(
    obs: Any,
    X_sub: np.ndarray,
    eps: float = 1e-6,
    global_mode: str = "all_cells",
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Compute 26-row x K-isoform log2(enrichment) matrix across pooled Samples 5-7:
      enrichment = (mean_count_in_celltype + eps) / (mean_count_global + eps),
      clipped to [-5, +5] for heatmap display.
    """
    mapped = np.array([EXACT_26_MAP.get(str(x), None) for x in obs["cell_label"]], dtype=object)
    if global_mode == "mapped26_only":
        gmask = np.array([m is not None for m in mapped], dtype=bool)
    else:
        gmask = np.ones(len(mapped), dtype=bool)
    gmean = X_sub[gmask].mean(axis=0)
    mat = np.zeros((len(ROWS_26), X_sub.shape[1]), dtype=np.float64)
    counts_by_row: dict[str, int] = {}
    for ri, rname in enumerate(ROWS_26):
        rmask = mapped == rname
        counts_by_row[rname] = int(rmask.sum())
        cmean = X_sub[rmask].mean(axis=0)
        mat[ri] = np.log2((cmean + eps) / (gmean + eps))
    return mat, counts_by_row


def write_metrics(out_dir: Path, metrics: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
