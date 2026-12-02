# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""Figure 5M: Bulk RNA-seq expression of NR2F1 and NR2F2 after 7 days of RFX4 vs GFP overexpression."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA_DIR / "GSE216479_TF_RSEM_TPM.csv.gz")
    genes = ["NR2F1", "NR2F2"]
    gfp_cols = ["GFP_mTeSR_D7_S1", "GFP_mTeSR_D7_S2"]
    gfp_np_cols = ["GFP_NP_D7_S1", "GFP_NP_D7_S2"]
    rfx4_cols = ["RFX4_D7_S1", "RFX4_D7_S2"]

    rows = []
    for gene in genes:
        rec = df.loc[df["Gene ID"] == gene].iloc[0]
        gfp_raw = np.array([float(rec[c]) for c in gfp_cols])
        gfp_np_raw = np.array([float(rec[c]) for c in gfp_np_cols])
        rfx4_raw = np.array([float(rec[c]) for c in rfx4_cols])

        gfp_l2 = np.log2(gfp_raw + 1.0)
        gfp_np_l2 = np.log2(gfp_np_raw + 1.0)
        rfx4_l2 = np.log2(rfx4_raw + 1.0)

        t_stat, p_val = stats.ttest_ind(rfx4_l2, gfp_l2, equal_var=True)
        fc_plus1 = float((rfx4_raw.mean() + 1.0) / (gfp_raw.mean() + 1.0))

        rows.append(
            {
                "gene": gene,
                "gfp_d7_tpm_mean": float(gfp_raw.mean()),
                "gfp_d7_log2_mean": float(gfp_l2.mean()),
                "gfp_d7_log2_sem": float(gfp_l2.std(ddof=1) / np.sqrt(len(gfp_l2))),
                "gfp_np_d7_log2_mean": float(gfp_np_l2.mean()),
                "rfx4_d7_tpm_mean": float(rfx4_raw.mean()),
                "rfx4_d7_log2_mean": float(rfx4_l2.mean()),
                "rfx4_d7_log2_sem": float(rfx4_l2.std(ddof=1) / np.sqrt(len(rfx4_l2))),
                "fold_change_tpm_plus1": fc_plus1,
                "ttest_p": float(p_val),
            }
        )

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "fig5m_nr2f1_nr2f2_bulk_tpm.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.1, 3.2), dpi=200)
    x = np.arange(len(genes))
    width = 0.34

    gfp_means = res["gfp_d7_log2_mean"].to_numpy()
    gfp_sems = res["gfp_d7_log2_sem"].to_numpy()
    rfx4_means = res["rfx4_d7_log2_mean"].to_numpy()
    rfx4_sems = res["rfx4_d7_log2_sem"].to_numpy()

    ax.bar(x - width / 2, gfp_means, width=width, color="#bdbdbd", yerr=gfp_sems, capsize=3, label="GFP")
    ax.bar(x + width / 2, rfx4_means, width=width, color="#4497d2", yerr=rfx4_sems, capsize=3, label="RFX4")

    # Downward arrows above undetectable GFP bars matching published Figure 5M
    for xi in x:
        ax.annotate(
            "",
            xy=(xi - width / 2, 0.15),
            xytext=(xi - width / 2, 1.15),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
        )

    for xi, (m, s, p) in enumerate(zip(rfx4_means, rfx4_sems, res["ttest_p"])):
        stars = "****" if p < 1e-4 else ("***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns")))
        ax.text(xi + width / 2, m + s + 0.18, stars, ha="center", va="bottom", fontsize=10)

    ax.set_title("RNA-seq", fontsize=11, pad=6)
    ax.set_ylabel("log$_2$(TPM + 1)", fontsize=10.5)
    ax.set_ylim(0, 6.2)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xticks(x)
    ax.set_xticklabels(genes, rotation=45, ha="right", fontstyle="italic", fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, handlelength=1.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig5m.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    r1 = res.set_index("gene").loc["NR2F1"]
    r2 = res.set_index("gene").loc["NR2F2"]
    metrics = {
        "n_replicates_per_condition": 2,
        "nr2f1_gfp_d7_log2_tpm1": round(float(r1["gfp_d7_log2_mean"]), 3),
        "nr2f1_rfx4_d7_log2_tpm1": round(float(r1["rfx4_d7_log2_mean"]), 3),
        "nr2f2_gfp_d7_log2_tpm1": round(float(r2["gfp_d7_log2_mean"]), 3),
        "nr2f2_rfx4_d7_log2_tpm1": round(float(r2["rfx4_d7_log2_mean"]), 3),
        "nr2f2_rfx4_vs_gfp_fc": round(float(r2["fold_change_tpm_plus1"]), 3),
        "nr2f1_ttest_p": round(float(r1["ttest_p"]), 6),
        "nr2f2_ttest_p": round(float(r2["ttest_p"]), 6),
        "both_genes_ttest_p_lt_1e4": bool(float(r1["ttest_p"]) < 1e-4 and float(r2["ttest_p"]) < 1e-4),
        "nr2f1_and_nr2f2_upregulated_in_rfx4": bool(
            r1["rfx4_d7_log2_mean"] > 2.0 and r2["rfx4_d7_log2_mean"] > 4.5 and r2["rfx4_d7_log2_mean"] > r1["rfx4_d7_log2_mean"]
        ),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
