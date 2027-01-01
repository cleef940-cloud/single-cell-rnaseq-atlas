"""Per-cell QC, mitochondrial diagnostics, and doublet detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from src.config import MAX_GENES, MIN_COUNTS, MIN_GENES, RANDOM_SEED


def calculate_qc(adata: AnnData) -> AnnData:
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )
    return adata


def mitochondrial_diagnostic(adata: AnnData) -> dict:
    """GEO GSE96583 matrices contain MT- rows with zero counts."""
    mt_mask = adata.var["mt"].to_numpy()
    mt_counts = np.asarray(adata[:, mt_mask].X.sum()).item() if mt_mask.any() else 0.0
    return {
        "n_mt_genes": int(mt_mask.sum()),
        "total_mt_umis": float(mt_counts),
        "max_pct_mt": float(adata.obs["pct_counts_mt"].max()),
        "mito_filter_informative": bool(mt_counts > 0),
    }


def apply_cell_filters(adata: AnnData) -> tuple[AnnData, pd.DataFrame]:
    """Keep demuxlet singlets that pass gene and count thresholds.

    Mitochondrial percentage is recorded but not used as a filter: every
    MT- gene in the deposited matrices has zero counts.
    """
    obs = adata.obs
    reasons = pd.DataFrame(index=adata.obs_names)
    reasons["demuxlet_singlet"] = obs["demuxlet"].eq("singlet")
    reasons["min_genes"] = obs["n_genes_by_counts"] >= MIN_GENES
    reasons["max_genes"] = obs["n_genes_by_counts"] <= MAX_GENES
    reasons["min_counts"] = obs["total_counts"] >= MIN_COUNTS
    reasons["author_label"] = obs["author_cell_type"].notna() & obs["author_cell_type"].ne("NA")
    keep = reasons.all(axis=1)
    summary = pd.DataFrame(
        {
            "rule": [
                "loaded droplets",
                "demuxlet singlets",
                f"n_genes >= {MIN_GENES}",
                f"n_genes <= {MAX_GENES}",
                f"total_counts >= {MIN_COUNTS}",
                "author cell-type label present",
                "all filters",
            ],
            "n_cells": [
                adata.n_obs,
                int(reasons["demuxlet_singlet"].sum()),
                int(reasons["min_genes"].sum()),
                int(reasons["max_genes"].sum()),
                int(reasons["min_counts"].sum()),
                int(reasons["author_label"].sum()),
                int(keep.sum()),
            ],
        }
    )
    filtered = adata[keep].copy()
    filtered.obs["qc_pass"] = True
    return filtered, summary


def run_scrublet(adata: AnnData) -> AnnData:
    """Run Scrublet separately in each 10x library."""
    adata = adata.copy()
    sc.pp.scrublet(
        adata,
        batch_key="library",
        random_state=RANDOM_SEED,
        verbose=False,
    )
    adata.obs["scrublet_doublet"] = adata.obs["predicted_doublet"].astype(bool)
    return adata


def scrublet_vs_demuxlet(adata_all: AnnData) -> pd.DataFrame:
    """Compare Scrublet calls with demuxlet singlet/doublet/ambiguous labels."""
    tab = pd.crosstab(
        adata_all.obs["demuxlet"],
        adata_all.obs["scrublet_doublet"].map({True: "scrublet_doublet", False: "scrublet_singlet"}),
        margins=True,
    )
    return tab
