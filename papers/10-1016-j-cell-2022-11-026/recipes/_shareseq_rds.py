"""Shared pure-Python reader for the double-gzipped Seurat v4 SHARE-seq RDS object."""

from __future__ import annotations

import gzip
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rdata.parser as rp
from scipy import sparse


def deref(obj):
    seen: set[int] = set()
    while obj is not None and getattr(obj, "referenced_object", None) is not None:
        if id(obj) in seen:
            break
        seen.add(id(obj))
        obj = obj.referenced_object
    return obj


def sym_name(tag) -> str:
    tag = deref(tag)
    if tag is None:
        return ""
    val = deref(getattr(tag, "value", None))
    if hasattr(val, "value"):
        val = val.value
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def attrs_to_dict(obj) -> dict:
    obj = deref(obj)
    if obj is None or obj.attributes is None:
        return {}
    out: dict = {}
    cur = deref(obj.attributes)
    steps = 0
    while cur is not None and steps < 500:
        steps += 1
        tname = getattr(cur.info.type, "name", str(cur.info.type))
        if "NIL" in tname:
            break
        k = sym_name(cur.tag)
        if isinstance(cur.value, tuple) and len(cur.value) == 2:
            car, cdr = cur.value
            if k:
                out[k] = deref(car)
            cur = deref(cdr)
        else:
            break
    return out


def r_str_list(obj) -> list[str]:
    obj = deref(obj)
    if obj is None or obj.value is None:
        return []
    vals = obj.value
    if isinstance(vals, (bytes, str)):
        return [vals.decode("utf-8", errors="replace") if isinstance(vals, bytes) else vals]
    out: list[str] = []
    for item in vals:
        item = deref(item)
        v = getattr(item, "value", item)
        if isinstance(v, bytes):
            v = v.decode("utf-8", errors="replace")
        out.append(str(v) if v is not None else "")
    return out


def r_vec_as_dict(obj) -> dict:
    obj = deref(obj)
    if obj is None or obj.value is None:
        return {}
    a = attrs_to_dict(obj)
    names = r_str_list(a.get("names")) if "names" in a else []
    items = obj.value
    if not isinstance(items, (list, tuple)):
        return {}
    if names and len(names) == len(items):
        return {str(k): deref(v) for k, v in zip(names, items)}
    return {str(i): deref(v) for i, v in enumerate(items)}


def r_factor_to_strings(obj) -> list[str]:
    obj = deref(obj)
    a = attrs_to_dict(obj)
    if "levels" in a:
        levels = r_str_list(a["levels"])
        idx = np.asarray(obj.value, dtype=np.int64)
        return [levels[i - 1] if 1 <= i <= len(levels) else "" for i in idx]
    return r_str_list(obj)


def parse_shareseq_rds(data_dir: Path, out_dir: Path) -> dict:
    """Decompress double-gzipped GSE217215_201218_ATAC_subsample.rds.gz and return root Seurat attrs."""
    src = data_dir / "GSE217215_201218_ATAC_subsample.rds.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "atac_subsample.rds"
        with gzip.open(src, "rb") as g1:
            with gzip.GzipFile(fileobj=g1, mode="rb") as g2, open(tmp, "wb") as fout:
                shutil.copyfileobj(g2, fout, length=16 * 1024 * 1024)
        parsed = rp.parse_file(str(tmp))
    root = deref(parsed.object)
    return attrs_to_dict(root)


def extract_metadata(root_attrs: dict) -> pd.DataFrame:
    """Extract cell metadata DataFrame (sub.cluster, TF, timept, nCount_RNA, nCount_ATAC)."""
    md = r_vec_as_dict(root_attrs["meta.data"])
    df = pd.DataFrame(
        {
            "sub_cluster": r_factor_to_strings(md["sub.cluster"]),
            "TF": r_factor_to_strings(md["TF"]),
            "timept": r_factor_to_strings(md["timept"]),
            "nCount_RNA": np.asarray(deref(md["nCount_RNA"]).value, dtype=np.float64),
            "nCount_ATAC": np.asarray(deref(md["nCount_ATAC"]).value, dtype=np.float64),
        }
    )
    # Also attach dot-formatted cluster labels matching Figure 6A-C ("1_0" -> "1.0")
    df["cluster_label"] = df["sub_cluster"].str.replace("_", ".", regex=False)
    return df


def extract_wnn_umap(root_attrs: dict) -> np.ndarray:
    """Extract (69085, 2) WNN UMAP coordinates in Fortran order."""
    reds = r_vec_as_dict(root_attrs["reductions"])
    wnn = attrs_to_dict(reds["wnn.umap"])
    emb_obj = deref(wnn["cell.embeddings"])
    dim = np.asarray(attrs_to_dict(emb_obj)["dim"].value, dtype=int).tolist()
    return np.asarray(emb_obj.value, dtype=np.float64).reshape((dim[0], dim[1]), order="F")


def extract_dgc_matrix(slot_obj) -> tuple[sparse.csc_matrix, list[str], list[str]]:
    """Convert an R Matrix::dgCMatrix S4 object into a SciPy CSC matrix plus row/col names."""
    a = attrs_to_dict(slot_obj)
    dim = np.asarray(a["Dim"].value, dtype=np.int64).tolist()
    i_arr = np.asarray(a["i"].value, dtype=np.int32)
    p_arr = np.asarray(a["p"].value, dtype=np.int32)
    x_arr = np.asarray(a["x"].value, dtype=np.float32)
    dn = deref(a["Dimnames"]).value
    rownames = r_str_list(dn[0])
    colnames = r_str_list(dn[1])
    mat = sparse.csc_matrix((x_arr, i_arr, p_arr), shape=(int(dim[0]), int(dim[1])))
    return mat, rownames, colnames


def extract_chromvar_and_motifs(root_attrs: dict) -> tuple[np.ndarray, list[str], dict[str, str]]:
    """Extract (633, 69085) chromVAR deviation z-score matrix and motif-ID-to-TF mapping."""
    assays = r_vec_as_dict(root_attrs["assays"])
    cv_a = attrs_to_dict(assays["chromvar"])
    data_obj = deref(cv_a["data"])
    da = attrs_to_dict(data_obj)
    dim = np.asarray(da["dim"].value, dtype=int).tolist()
    mat = np.asarray(data_obj.value, dtype=np.float32).reshape((dim[0], dim[1]), order="F")
    dn = deref(da["dimnames"]).value
    motif_ids = r_str_list(dn[0])

    atac_a = attrs_to_dict(assays["ATAC"])
    motifs_a = attrs_to_dict(atac_a["motifs"])
    mnames_dict = r_vec_as_dict(motifs_a["motif.names"])
    motif_to_tf = {k: (r_str_list(v)[0] if r_str_list(v) else "") for k, v in mnames_dict.items()}
    return mat, motif_ids, motif_to_tf
