"""Shared MIT clean-room helpers for RunPapers Track 1 desktop recipes (10.1016/j.cell.2026.08.006)."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any

# Flat filenames in $RP_DATA_DIR matching data-manifest-desktop.toml
FILES = {
    "data_s1": "1-s2.0-S0092867426009335-mmc2.xlsx",
    "data_s2": "1-s2.0-S0092867426009335-mmc3.zip",
    "data_s3": "1-s2.0-S0092867426009335-mmc4.xlsx",
    "data_s4": "1-s2.0-S0092867426009335-mmc5.xlsx",
    "data_s5": "1-s2.0-S0092867426009335-mmc6.xlsx",
    "data_s6": "1-s2.0-S0092867426009335-mmc7.xlsx",
    "data_s7": "1-s2.0-S0092867426009335-mmc8.xlsx",
    "data_s8": "1-s2.0-S0092867426009335-mmc9.xlsx",
    "data_s9": "1-s2.0-S0092867426009335-mmc10.xlsx",
    "data_s10": "1-s2.0-S0092867426009335-mmc11.xlsx",
    "data_s11": "1-s2.0-S0092867426009335-mmc12.xlsx",
    "data_s12": "1-s2.0-S0092867426009335-mmc13.xlsx",
    "data_s13": "1-s2.0-S0092867426009335-mmc14.xlsx",
    "gse294239_annotation": "GSE294239_annotation.h5ad",
}


def get_dirs() -> tuple[Path, Path]:
    """Return (data_dir, out_dir) from RP_DATA_DIR and RP_OUT_DIR."""
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).expanduser().resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def get_seed() -> int:
    return int(os.environ.get("RP_SEED", "42"))


def data_path(data_dir: Path, data_id: str) -> Path:
    p = data_dir / FILES[data_id]
    if not p.exists():
        raise FileNotFoundError(f"Required input {data_id!r} not found at {p}")
    return p


def read_xlsx_sheet(path: Path, sheet: str):
    """Fast pure-Python Excel sheet reader via python-calamine returning a pandas DataFrame."""
    import pandas as pd
    from python_calamine import CalamineWorkbook

    wb = CalamineWorkbook.from_path(str(path))
    rows = wb.get_sheet_by_name(sheet).to_python()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows[1:], columns=rows[0])


def read_xlsx_sheets(path: Path, sheets: list[str]) -> dict[str, Any]:
    """Open workbook once and read multiple sheets as DataFrames."""
    import pandas as pd
    from python_calamine import CalamineWorkbook

    wb = CalamineWorkbook.from_path(str(path))
    out = {}
    for s in sheets:
        rows = wb.get_sheet_by_name(s).to_python()
        out[s] = pd.DataFrame(rows[1:], columns=rows[0]) if rows else pd.DataFrame()
    return out


def read_xlsx_raw_rows(path: Path, sheet: str) -> list[list[Any]]:
    from python_calamine import CalamineWorkbook

    wb = CalamineWorkbook.from_path(str(path))
    return wb.get_sheet_by_name(sheet).to_python()


def read_xlsb_from_zip(zip_path: Path, sheets: list[str], member: str = "cell_14648_mmc3.xlsb") -> dict[str, list[list[Any]]]:
    """Stream specific sheets from an .xlsb inside a .zip archive via python-calamine."""
    from python_calamine import CalamineWorkbook

    out = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member) as fh:
            wb = CalamineWorkbook.from_filelike(fh)
            for s in sheets:
                out[s] = wb.get_sheet_by_name(s).to_python()
    return out


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 250,
    })
    return plt


def save_figure(fig, out_dir: Path, name: str, dpi: int = 250) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")


def write_metrics(out_dir: Path, metrics: dict[str, Any]) -> None:
    def _clean(v):
        import numpy as np
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return None if np.isnan(v) else float(v)
        if isinstance(v, dict):
            return {k: _clean(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_clean(val) for val in v]
        return v

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(_clean(metrics), fh, indent=2)
