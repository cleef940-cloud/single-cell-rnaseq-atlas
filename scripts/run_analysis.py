#!/usr/bin/env python3
"""Run the full Kang IFN-beta atlas analysis and write figures plus tables."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import (
    annotate_clusters_by_markers,
    annotation_agreement,
    choose_resolution,
    condition_separation,
    consensus_annotation,
    donor_mixing_score,
    leiden_sensitivity,
    neighbor_umap,
    normalize_and_hvg,
    run_celltypist,
    run_harmony,
    run_pca,
    score_marker_sets,
)
from src.composition import donor_proportions, paired_composition_tests
from src.config import (
    DATA_DIR,
    DEFAULT_RESOLUTION,
    DOTPLOT_MARKERS,
    FIGURE_DIR,
    IFN_GENES,
    RANDOM_SEED,
    RAW_DIR,
    RESULTS_DIR,
)
from src.de import (
    cell_level_wilcoxon,
    make_pseudobulk,
    run_hallmark_enrichment,
    run_pydeseq2,
)
from src.io import download_hallmark_gmt, download_kang_geo, load_kang_batch2, use_symbol_names
from src.plots import (
    plot_annotation_heatmap,
    plot_composition,
    plot_composition_forest,
    plot_de_counts,
    plot_enrichment,
    plot_hvg,
    plot_integration_umaps,
    plot_marker_dotplot,
    plot_pca_variance,
    plot_pipeline,
    plot_pseudoreplication,
    plot_qc_scatter,
    plot_qc_violins,
    plot_resolution,
    plot_scrublet_scores,
    plot_umap_annotation,
    plot_volcano,
)
from src.qc import (
    apply_cell_filters,
    calculate_qc,
    mitochondrial_diagnostic,
    run_scrublet,
    scrublet_vs_demuxlet,
)

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1
sc.settings.autoshow = False
np.random.seed(RANDOM_SEED)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    download_kang_geo(RAW_DIR)
    gmt_path = download_hallmark_gmt(DATA_DIR / "MSigDB_Hallmark_2020.gmt")

    adata = load_kang_batch2(RAW_DIR)
    adata = use_symbol_names(adata)
    adata = calculate_qc(adata)
    mito = mitochondrial_diagnostic(adata)
    plot_pipeline()
    plot_qc_violins(adata)
    plot_qc_scatter(adata)

    # Scrublet on all droplets so the comparison with demuxlet is fair.
    adata_scrub = run_scrublet(adata)
    plot_scrublet_scores(adata_scrub)
    scrub_table = scrublet_vs_demuxlet(adata_scrub)
    scrub_table.to_csv(RESULTS_DIR / "scrublet_vs_demuxlet.csv")

    adata_f, filter_summary = apply_cell_filters(adata_scrub)
    # Drop residual Scrublet doublets among demuxlet singlets.
    n_before_scrub = adata_f.n_obs
    adata_f = adata_f[~adata_f.obs["scrublet_doublet"]].copy()
    filter_summary = pd.concat(
        [
            filter_summary,
            pd.DataFrame(
                {
                    "rule": ["Scrublet singlets after other filters"],
                    "n_cells": [adata_f.n_obs],
                }
            ),
        ],
        ignore_index=True,
    )
    filter_summary.to_csv(RESULTS_DIR / "qc_filter_summary.csv", index=False)

    # Gene filter after cell QC.
    sc.pp.filter_genes(adata_f, min_cells=3)

    adata_f = normalize_and_hvg(adata_f)
    plot_hvg(adata_f)
    adata_f = run_pca(adata_f)
    plot_pca_variance(adata_f)

    # Uncorrected neighbourhood graph and UMAP.
    neighbor_umap(adata_f, use_rep="X_pca", key_added="uncorrected")
    adata_f.obsm["X_umap_uncorrected"] = adata_f.obsm["X_umap"].copy()

    adata_f = run_harmony(adata_f, key="donor")
    neighbor_umap(adata_f, use_rep="X_pca_harmony")
    plot_integration_umaps(adata_f)

    mixing = {
        "donor_silhouette_pca": donor_mixing_score(adata_f, "X_pca"),
        "donor_silhouette_harmony": donor_mixing_score(adata_f, "X_pca_harmony"),
        "condition_silhouette_pca": condition_separation(adata_f, "X_pca"),
        "condition_silhouette_harmony": condition_separation(adata_f, "X_pca_harmony"),
    }

    sensitivity = leiden_sensitivity(adata_f)
    chosen = choose_resolution(sensitivity)
    # Keep the default if it is within 0.02 ARI of the best score.
    if abs(chosen - DEFAULT_RESOLUTION) > 0 and sensitivity.loc[
        sensitivity["resolution"].eq(DEFAULT_RESOLUTION), "ari_vs_author"
    ].iloc[0] >= sensitivity["ari_vs_author"].max() - 0.02:
        chosen = DEFAULT_RESOLUTION
    sensitivity.to_csv(RESULTS_DIR / "leiden_sensitivity.csv", index=False)
    plot_resolution(sensitivity, chosen)
    sc.tl.leiden(
        adata_f,
        resolution=chosen,
        key_added="leiden",
        random_state=RANDOM_SEED,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )

    sc.tl.rank_genes_groups(adata_f, groupby="leiden", method="wilcoxon", pts=True)
    markers = sc.get.rank_genes_groups_df(adata_f, group=None)
    markers = markers.groupby("group", observed=True).head(15)
    markers.to_csv(RESULTS_DIR / "leiden_markers_top15.csv", index=False)

    adata_f = score_marker_sets(adata_f)
    cluster_map = annotate_clusters_by_markers(adata_f, "leiden")
    cluster_map.to_csv(RESULTS_DIR / "cluster_marker_annotation.csv")
    adata_f = run_celltypist(adata_f)
    adata_f = consensus_annotation(adata_f, "leiden", cluster_map)
    # Drop the small unassigned remainder from downstream condition tests.
    adata_f = adata_f[adata_f.obs["cell_type"].astype(str).ne("Unassigned")].copy()
    agreement = annotation_agreement(adata_f)
    agreement.to_csv(RESULTS_DIR / "annotation_agreement.csv", index=False)
    plot_umap_annotation(adata_f)
    plot_marker_dotplot(adata_f, DOTPLOT_MARKERS)
    plot_annotation_heatmap(adata_f)

    prop = donor_proportions(adata_f)
    tests = paired_composition_tests(prop)
    prop.to_csv(RESULTS_DIR / "donor_proportions.csv", index=False)
    tests.to_csv(RESULTS_DIR / "composition_tests.csv", index=False)
    plot_composition(prop, tests)
    plot_composition_forest(tests)

    author_prop = donor_proportions(adata_f, cell_type_key="author_cell_type")
    author_tests = paired_composition_tests(author_prop, cell_type_key="author_cell_type")
    author_tests.to_csv(RESULTS_DIR / "composition_tests_author_labels.csv", index=False)

    de_summaries = []
    de_tables = {}
    for cell_type in adata_f.obs["cell_type"].astype(str).unique():
        counts, meta = make_pseudobulk(adata_f, cell_type)
        if counts.empty or meta["condition"].nunique() < 2 or meta["donor"].nunique() < 4:
            de_summaries.append(
                {
                    "cell_type": cell_type,
                    "n_samples": int(meta.shape[0]) if not meta.empty else 0,
                    "n_genes_tested": 0,
                    "n_significant": 0,
                    "n_up": 0,
                    "n_down": 0,
                    "skipped": True,
                }
            )
            continue
        res = run_pydeseq2(counts, meta)
        res.to_csv(RESULTS_DIR / f"de_{cell_type.replace(' ', '_').replace('+', 'pos')}.csv", index=False)
        de_tables[cell_type] = res
        de_summaries.append(
            {
                "cell_type": cell_type,
                "n_samples": int(meta.shape[0]),
                "n_donors": int(meta["donor"].nunique()),
                "n_genes_tested": int(res["padj"].notna().sum()),
                "n_significant": int(res["significant"].sum()),
                "n_up": int((res["significant"] & (res["log2FoldChange"] > 0)).sum()),
                "n_down": int((res["significant"] & (res["log2FoldChange"] < 0)).sum()),
                "skipped": False,
            }
        )
    de_summary = pd.DataFrame(de_summaries).sort_values("n_significant", ascending=False)
    de_summary.to_csv(RESULTS_DIR / "de_summary.csv", index=False)
    plot_de_counts(de_summary)

    top_cell = de_summary.loc[~de_summary["skipped"]].iloc[0]["cell_type"]
    top_res = de_tables[top_cell]
    plot_volcano(top_res, top_cell)

    # Genome-wide comparison: cell-level Wilcoxon versus donor-level pseudobulk.
    # The inflation from pseudoreplication is clearest among genes that are
    # not significant once donors, rather than cells, are the replicates.
    cell_stats = cell_level_wilcoxon(adata_f, top_cell, [])
    merged = cell_stats.merge(
        top_res[["gene", "pvalue", "padj", "log2FoldChange"]].rename(
            columns={"padj": "pseudobulk_padj"}
        ),
        left_on="names",
        right_on="gene",
        how="inner",
    )
    compare = merged.rename(
        columns={
            "pvals": "cell_pvalue",
            "pvalue": "pseudobulk_pvalue",
            "abs_z": "cell_abs_z",
        }
    )
    if "cell_abs_z" not in compare.columns:
        compare["cell_abs_z"] = np.nan
    compare = compare[
        [
            "gene",
            "cell_pvalue",
            "pseudobulk_pvalue",
            "pseudobulk_padj",
            "cell_abs_z",
            "log2FoldChange",
        ]
    ]
    compare.to_csv(RESULTS_DIR / "pseudoreplication_compare.csv", index=False)
    plot_pseudoreplication(compare)
    nullish = compare.loc[compare["pseudobulk_padj"].fillna(1) >= 0.05]
    pseudo_summary = {
        "n_genes_compared": int(len(compare)),
        "cell_level_p_lt_0.05": float((compare["cell_pvalue"] < 0.05).mean()),
        "pseudobulk_p_lt_0.05": float((compare["pseudobulk_pvalue"] < 0.05).mean()),
        "n_pseudobulk_not_significant": int(len(nullish)),
        "cell_level_p_lt_0.05_among_pseudobulk_ns": float((nullish["cell_pvalue"] < 0.05).mean())
        if len(nullish)
        else None,
    }
    small = compare.loc[compare["log2FoldChange"].abs() < 0.25]
    pseudo_summary.update(
        {
            "n_small_effect_genes": int(len(small)),
            "cell_p_lt_0.05_small_effect": float((small["cell_pvalue"] < 0.05).mean()),
            "pseudobulk_p_lt_0.05_small_effect": float((small["pseudobulk_pvalue"] < 0.05).mean()),
            "n_cell_sig_but_pseudobulk_fdr_ns": int(
                ((compare["cell_pvalue"] < 0.05) & (compare["pseudobulk_padj"] >= 0.05)).sum()
            ),
            "n_cell_p_lt_1e-10_but_pseudobulk_fdr_ns": int(
                ((compare["cell_pvalue"] < 1e-10) & (compare["pseudobulk_padj"] >= 0.05)).sum()
            ),
            "max_cell_abs_z": float(compare["cell_abs_z"].max()),
        }
    )

    enrich = run_hallmark_enrichment(top_res, gmt_path)
    enrich.to_csv(RESULTS_DIR / "hallmark_gsea.csv", index=False)
    plot_enrichment(enrich)

    ifn_rows = top_res[top_res["gene"].isin(IFN_GENES)][
        ["gene", "log2FoldChange", "pvalue", "padj"]
    ].sort_values("padj")
    ifn_rows.to_csv(RESULTS_DIR / "ifn_marker_de.csv", index=False)

    summary = {
        "n_loaded": int(adata.n_obs),
        "n_after_qc": int(adata_f.n_obs),
        "n_genes": int(adata_f.n_vars),
        "n_donors": int(adata_f.obs["donor"].nunique()),
        "n_scrublet_removed_after_filters": int(n_before_scrub - adata_f.n_obs),
        "mito": mito,
        "mixing": mixing,
        "leiden_resolution": chosen,
        "n_leiden": int(adata_f.obs["leiden"].nunique()),
        "annotation_agreement": agreement.to_dict(orient="records"),
        "composition": tests.to_dict(orient="records"),
        "composition_author_labels": author_tests.to_dict(orient="records"),
        "de_summary": de_summary.to_dict(orient="records"),
        "top_cell_type": top_cell,
        "top_enrichment": enrich.head(8).to_dict(orient="records"),
        "ifn_genes": ifn_rows.to_dict(orient="records"),
        "pseudoreplication": pseudo_summary,
        "cell_type_counts": adata_f.obs["cell_type"].astype(str).value_counts().to_dict(),
        "condition_counts": adata_f.obs["condition"].value_counts().to_dict(),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ["n_loaded", "n_after_qc", "leiden_resolution", "top_cell_type"]}, indent=2))
    print("cell types", summary["cell_type_counts"])
    print(agreement.to_string(index=False))
    print(de_summary.to_string(index=False))
    print("Wrote figures to", FIGURE_DIR)
    print("Wrote tables to", RESULTS_DIR)


if __name__ == "__main__":
    main()
