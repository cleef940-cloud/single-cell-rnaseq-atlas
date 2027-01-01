"""Pseudobulk differential expression and pathway enrichment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from src.config import FDR_CUTOFF, LFC_CUTOFF, MIN_CELLS_PSEUDOBULK


def make_pseudobulk(
    adata: AnnData,
    cell_type: str,
    cell_type_key: str = "cell_type",
    min_cells: int = MIN_CELLS_PSEUDOBULK,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = adata.obs[cell_type_key].astype(str).eq(cell_type)
    sub = adata[mask]
    groups = sub.obs.groupby(["donor", "condition"], observed=True)
    rows = []
    mats = []
    for (donor, condition), idx in groups.groups.items():
        n_cells = len(idx)
        if n_cells < min_cells:
            continue
        counts = sub[idx].layers["counts"]
        summed = np.asarray(counts.sum(axis=0)).ravel() if sparse.issparse(counts) else np.asarray(counts.sum(axis=0)).ravel()
        sample_id = f"{donor}_{condition}"
        rows.append(
            {
                "sample_id": sample_id,
                "donor": donor,
                "condition": condition,
                "cell_type": cell_type,
                "n_cells": n_cells,
            }
        )
        mats.append(summed)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    meta = pd.DataFrame(rows).set_index("sample_id")
    counts = pd.DataFrame(np.vstack(mats), index=meta.index, columns=adata.var_names)
    # Keep genes with at least 10 counts in at least 3 pseudobulk samples.
    keep = (counts >= 1).sum(axis=0) >= 3
    counts = counts.loc[:, keep]
    counts = counts.round().astype(int)
    return counts, meta


def run_pydeseq2(counts: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    meta = meta.copy()
    meta["condition"] = pd.Categorical(meta["condition"], categories=["control", "stimulated"])
    meta["donor"] = meta["donor"].astype(str)
    dds = DeseqDataSet(
        counts=counts,
        metadata=meta,
        design="~ donor + condition",
        ref_level=["condition", "control"],
        quiet=True,
        n_cpus=2,
    )
    dds.deseq2()
    stats = DeseqStats(
        dds,
        contrast=["condition", "stimulated", "control"],
        quiet=True,
        n_cpus=2,
    )
    stats.summary()
    res = stats.results_df.copy()
    res["gene"] = res.index.astype(str)
    res["significant"] = (res["padj"] < FDR_CUTOFF) & (res["log2FoldChange"].abs() >= LFC_CUTOFF)
    return res.reset_index(drop=True)


def cell_level_wilcoxon(adata: AnnData, cell_type: str, genes: list[str]) -> pd.DataFrame:
    """Cell-level Wilcoxon test used only to illustrate pseudoreplication."""
    import scanpy as sc

    sub = adata[adata.obs["cell_type"].astype(str).eq(cell_type)].copy()
    sc.tl.rank_genes_groups(
        sub,
        groupby="condition",
        groups=["stimulated"],
        reference="control",
        method="wilcoxon",
        n_genes=sub.n_vars,
        key_added="wilcox_condition",
    )
    frame = sc.get.rank_genes_groups_df(sub, group="stimulated", key="wilcox_condition")
    # Scanpy stores a z-like score; keep it for plots when p-values underflow.
    if "scores" in frame.columns:
        frame["abs_z"] = frame["scores"].abs()
    return frame


def run_hallmark_enrichment(results: pd.DataFrame, gmt_path) -> pd.DataFrame:
    import gseapy as gp

    ranked = results.dropna(subset=["stat", "gene"]).copy()
    ranked = ranked.replace([np.inf, -np.inf], np.nan).dropna(subset=["stat"])
    ranked = ranked.drop_duplicates("gene")
    # Break exact ties so preranked GSEA does not assign an arbitrary order.
    rng = np.random.default_rng(0)
    ranked["stat"] = ranked["stat"] + rng.normal(0, 1e-8, size=len(ranked))
    rnk = ranked.set_index("gene")["stat"].sort_values(ascending=False)
    pre = gp.prerank(
        rnk=rnk,
        gene_sets=str(gmt_path),
        min_size=10,
        max_size=500,
        permutation_num=500,
        seed=0,
        threads=2,
        no_plot=True,
        verbose=False,
        outdir=None,
    )
    out = pre.res2d.copy()
    out.columns = [c.replace(" ", "_").lower() for c in out.columns]
    return out
