#!/usr/bin/env python3
"""Create the narrative analysis notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = [
    md(
        """
# IFN-beta stimulation of human PBMCs: a single-cell atlas

This notebook asks a translational question: **which immune lineages respond to interferon-beta, and is that response a change in cell abundance, a change in transcriptional state, or both?**

The data are the public Kang et al. 2018 multiplexed PBMC experiment ([GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)). Eight lupus donors were pooled, split into a control culture and a culture stimulated with IFN-beta for six hours, and sequenced on 10x. Demuxlet assigned each droplet back to its donor, so the design is paired: the same eight people are the replicates.

The notebook is written for a biotech translational team. Every comparison that supports a condition claim is made at the donor level. Cells are used to define lineages and to build those donor-level measurements.
"""
    ),
    md(
        """
## 1. Setup

Kaggle needs Internet enabled so the notebook can install packages and download the GEO matrices. No Kaggle dataset is required. The count matrices are about 73 MB and are not stored in the Git repository.

If this notebook is opened outside the repository, the next cell clones the public GitHub project so the helper modules in `src/` are available.
"""
    ),
    code(
        """
import importlib.util
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

REQUIRED = [
    "scanpy",
    "anndata",
    "leidenalg",
    "igraph",
    "scrublet",
    "harmonypy",
    "celltypist",
    "pydeseq2",
    "gseapy",
    "statsmodels",
    "sklearn",
]

missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]

if missing:
    packages = [
        "scanpy",
        "anndata",
        "leidenalg",
        "igraph",
        "scrublet",
        "harmonypy",
        "celltypist",
        "pydeseq2",
        "gseapy",
        "statsmodels",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "pandas",
        "numpy",
        "scipy",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
    print("Installed:", ", ".join(missing))
else:
    print("Required packages are already available.")
"""
    ),
    code(
        """
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("scanpy").setLevel(logging.ERROR)
logging.getLogger("anndata").setLevel(logging.ERROR)
logging.getLogger("harmonypy").setLevel(logging.ERROR)

def find_project_root() -> Path:
    here = Path.cwd().resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "src" / "io.py").exists():
            return candidate
    # Kaggle and other clean environments: clone the public repository.
    target = Path("/kaggle/working/single-cell-rnaseq-atlas")
    if not (target / "src" / "io.py").exists():
        clone_urls = [
            "https://github.com/cleef940-cloud/single-cell-rnaseq-atlas.git",
        ]
        cloned = False
        for url in clone_urls:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(target)],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0 and (target / "src" / "io.py").exists():
                cloned = True
                break
        if not cloned:
            # The analysis branch may not be merged to main yet.
            subprocess.check_call(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    "cursor/scrna-atlas-analysis-65aa",
                    "https://github.com/cleef940-cloud/single-cell-rnaseq-atlas.git",
                    str(target),
                ]
            )
    return target

ROOT = find_project_root()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scanpy as sc
from IPython.display import Image, display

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
    DOTPLOT_MARKERS,
    FIGURE_DIR,
    IFN_GENES,
    RANDOM_SEED,
    RAW_DIR,
    RESULTS_DIR,
)
from src.de import cell_level_wilcoxon, make_pseudobulk, run_hallmark_enrichment, run_pydeseq2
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
from src.qc import apply_cell_filters, calculate_qc, mitochondrial_diagnostic, run_scrublet, scrublet_vs_demuxlet

sc.settings.verbosity = 0
sc.settings.autoshow = False
np.random.seed(RANDOM_SEED)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def show(path):
    display(Image(filename=str(path)))

print("Project root:", ROOT)
"""
    ),
    md(
        """
## 2. Download the public counts

Batch 2 of GSE96583 is the stimulation experiment: GSM2560248 is the control library and GSM2560249 is the IFN-beta library. The GEO metadata table needs one repair before it can be joined. R's `make.unique()` renamed 313 stimulated barcodes that collided with control barcodes from `-1` to `-11`. Those suffixes are mapped back before the join, otherwise 313 cells would silently drop out.
"""
    ),
    code(
        """
download_kang_geo(RAW_DIR)
gmt_path = download_hallmark_gmt(DATA_DIR / "MSigDB_Hallmark_2020.gmt")
adata = load_kang_batch2(RAW_DIR)
adata = use_symbol_names(adata)
print(f"Loaded {adata.n_obs:,} droplets and {adata.n_vars:,} genes.")
print(adata.obs["condition"].value_counts().to_string())
print("Donors:", ", ".join(sorted(adata.obs["donor"].unique())))
plot_pipeline()
show(FIGURE_DIR / "pipeline.png")
"""
    ),
    md(
        """
## 3. Per-cell quality control

Standard PBMC filters use library size, genes detected, and mitochondrial fraction. The mitochondrial check is part of the workflow even though it cannot succeed on this deposit: all 13 `MT-` genes are present in the gene table, but every one of them has zero counts. Chromosome M was excluded before the matrices were posted to GEO. Reporting a mitochondrial filter here would be false. Ribosomal fraction is shown as a secondary diagnostic and is not used as a hard cutoff.

Demuxlet already labels singlets, doublets, and ambiguous droplets from donor genotypes. Scrublet is run separately in each library as an expression-based check. Demuxlet is the primary doublet filter because it uses genetic identity; Scrublet then removes residual predicted doublets among demuxlet singlets.
"""
    ),
    code(
        """
adata = calculate_qc(adata)
mito = mitochondrial_diagnostic(adata)
print(
    f"Mitochondrial genes: {mito['n_mt_genes']}; "
    f"total MT UMIs: {mito['total_mt_umis']:.0f}; "
    f"maximum mitochondrial %: {mito['max_pct_mt']:.2f}."
)
print("Mitochondrial filter informative:", mito["mito_filter_informative"])
plot_qc_violins(adata)
show(FIGURE_DIR / "qc_violins.png")
plot_qc_scatter(adata)
show(FIGURE_DIR / "qc_scatter.png")
"""
    ),
    code(
        """
adata = run_scrublet(adata)
plot_scrublet_scores(adata)
show(FIGURE_DIR / "scrublet_scores.png")
scrub_table = scrublet_vs_demuxlet(adata)
display(scrub_table)

adata_f, filter_summary = apply_cell_filters(adata)
adata_f = adata_f[~adata_f.obs["scrublet_doublet"]].copy()
sc.pp.filter_genes(adata_f, min_cells=3)
display(filter_summary)
print(f"Analysis set: {adata_f.n_obs:,} cells and {adata_f.n_vars:,} genes.")
print("No subsampling was applied. The full QC-passing set fits a CPU notebook.")
"""
    ),
    md(
        """
## 4. Normalisation, highly variable genes, and PCA

Counts are library-size normalised to 10,000 and log-transformed. Highly variable genes are chosen within each donor so that a single donor cannot dominate the feature set. PCA is fit on those genes. Thirty principal components are retained for the neighbourhood graph: the variance curve is already flattening by then, and later components add little lineage structure.
"""
    ),
    code(
        """
adata_f = normalize_and_hvg(adata_f)
print("Highly variable genes:", int(adata_f.var["highly_variable"].sum()))
plot_hvg(adata_f)
show(FIGURE_DIR / "hvg.png")
adata_f = run_pca(adata_f)
plot_pca_variance(adata_f)
show(FIGURE_DIR / "pca_variance.png")
"""
    ),
    md(
        """
## 5. Donor integration, compared with the uncorrected embedding

The eight donors were pooled in the same 10x wells, so donor is a biological replicate factor rather than a sequencing batch. Harmony is still applied, and only on donor. Condition is left uncorrected: removing it would erase the stimulation effect the study is designed to measure.

The comparison uses two silhouette scores on a fixed subsample of cells. A donor silhouette near zero or negative means donors are mixed. A positive condition silhouette means the stimulation shift is still visible.
"""
    ),
    code(
        """
neighbor_umap(adata_f, use_rep="X_pca", key_added="uncorrected")
adata_f.obsm["X_umap_uncorrected"] = adata_f.obsm["X_umap"].copy()
adata_f = run_harmony(adata_f, key="donor")
neighbor_umap(adata_f, use_rep="X_pca_harmony")

mixing = pd.Series(
    {
        "donor_silhouette_pca": donor_mixing_score(adata_f, "X_pca"),
        "donor_silhouette_harmony": donor_mixing_score(adata_f, "X_pca_harmony"),
        "condition_silhouette_pca": condition_separation(adata_f, "X_pca"),
        "condition_silhouette_harmony": condition_separation(adata_f, "X_pca_harmony"),
    }
)
display(mixing.to_frame("score").round(3))
plot_integration_umaps(adata_f)
show(FIGURE_DIR / "umap_integration.png")
"""
    ),
    md(
        """
## 6. Leiden clustering and resolution sensitivity

Resolution is a modelling choice, not a biological constant. Low resolution maximises agreement with eight author labels by merging rare populations. CD8 T cells, dendritic cells, and megakaryocytes need a finer partition. Resolution 0.8 is used because it yields a stable set of about 15 clusters and still recovers those lineages. The author-label ARI is reported as a diagnostic, not as the objective to maximise.
"""
    ),
    code(
        """
sensitivity = leiden_sensitivity(adata_f)
chosen = choose_resolution(sensitivity)
display(sensitivity.round(3))
print("Chosen resolution:", chosen)
plot_resolution(sensitivity, chosen)
show(FIGURE_DIR / "leiden_resolution.png")
sc.tl.leiden(
    adata_f,
    resolution=chosen,
    key_added="leiden",
    random_state=RANDOM_SEED,
    flavor="igraph",
    n_iterations=2,
    directed=False,
)
print("Leiden clusters:", adata_f.obs["leiden"].nunique())
"""
    ),
    md(
        """
## 7. Marker annotation, CellTypist, and validation

Clusters are labelled from canonical PBMC markers. Two details matter in this experiment. First, IFN-beta splits many lineages into control and stimulated clusters and lowers CD14 on classical monocytes, so S100A8 is used for the monocyte split. Second, CD8 T cells and NK cells share cytotoxic genes, so those mixed clusters are split by CD3D/CD3E rather than forced into one label.

CellTypist with the `Immune_All_High` model is the automated comparator. Author labels from Kang et al. are held out of the annotation and used only as an external check. The marker dotplot is the visual validation: each assigned lineage should light up its own markers and not the others.
"""
    ),
    code(
        """
adata_f = score_marker_sets(adata_f)
cluster_map = annotate_clusters_by_markers(adata_f, "leiden")
display(cluster_map[["marker_cell_type", "n_cells"]].sort_index())
adata_f = run_celltypist(adata_f)
adata_f = consensus_annotation(adata_f, "leiden", cluster_map)
adata_f = adata_f[adata_f.obs["cell_type"].astype(str).ne("Unassigned")].copy()

agreement = annotation_agreement(adata_f)
display(agreement.round(3))
display(adata_f.obs["cell_type"].value_counts().rename("n_cells").to_frame())
plot_umap_annotation(adata_f)
show(FIGURE_DIR / "umap_annotation.png")
plot_marker_dotplot(adata_f, DOTPLOT_MARKERS)
show(FIGURE_DIR / "marker_dotplot.png")
plot_annotation_heatmap(adata_f)
show(FIGURE_DIR / "annotation_agreement.png")
"""
    ),
    md(
        """
## 8. Cell-type composition, with donor-level uncertainty

A six-hour stimulation is not expected to create or destroy large PBMC lineages. Apparent composition changes are often annotation artefacts, especially when stimulation moves a lineage on the UMAP. Proportions are therefore computed **within each donor and condition**, and the paired difference is summarised with a 95% t interval across the eight donors. A Wilcoxon signed-rank test is reported as a sensitivity check. P-values are adjusted across cell types with Benjamini-Hochberg.

The same paired test is repeated on the held-out author labels. If a composition hit appears only under one annotation, it is not treated as a stable finding.
"""
    ),
    code(
        """
prop = donor_proportions(adata_f)
tests = paired_composition_tests(prop)
display(
    tests[
        [
            "cell_type",
            "mean_control",
            "mean_stimulated",
            "mean_delta",
            "ci95_low",
            "ci95_high",
            "t_padj",
            "wilcoxon_padj",
        ]
    ].round(4)
)
author_tests = paired_composition_tests(
    donor_proportions(adata_f, cell_type_key="author_cell_type"),
    cell_type_key="author_cell_type",
)
print("Author-label sensitivity analysis")
display(
    author_tests[
        ["cell_type", "mean_delta", "ci95_low", "ci95_high", "t_padj"]
    ].round(4)
)
plot_composition(prop, tests)
show(FIGURE_DIR / "composition.png")
plot_composition_forest(tests)
show(FIGURE_DIR / "composition_forest.png")
"""
    ),
    md(
        """
## 9. Condition-level differential expression by pseudobulk

Cells from one donor share that donor's baseline expression, capture effects, and stimulation response. A Wilcoxon test on thousands of cells treats those cells as independent replicates. The resulting p-values describe a difference between two pools of cells, not a reproducible donor-level effect, and they are anti-conservative for population inference. This is pseudoreplication.

The analysis therefore sums raw counts within each donor, condition, and cell type, then fits PyDESeq2 with design `~ donor + condition`. The donor term absorbs the paired structure. A gene is called significant at FDR < 0.05 and absolute log2 fold change of at least 1. Cell types need at least 20 cells in a donor-condition sample. Megakaryocytes are too rare for that rule and are not tested.

A cell-level Wilcoxon test is run only as a diagnostic, on the same CD14 monocyte genes, to show how small fold changes acquire extreme cell-level statistics.
"""
    ),
    code(
        """
de_summaries = []
de_tables = {}
for cell_type in adata_f.obs["cell_type"].astype(str).unique():
    counts, meta = make_pseudobulk(adata_f, cell_type)
    if counts.empty or meta["condition"].nunique() < 2 or meta["donor"].nunique() < 4:
        de_summaries.append(
            {
                "cell_type": cell_type,
                "n_samples": int(meta.shape[0]) if not meta.empty else 0,
                "n_significant": 0,
                "skipped": True,
            }
        )
        continue
    res = run_pydeseq2(counts, meta)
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
display(de_summary)
plot_de_counts(de_summary)
show(FIGURE_DIR / "de_counts.png")

top_cell = de_summary.loc[~de_summary["skipped"]].iloc[0]["cell_type"]
top_res = de_tables[top_cell]
print("Most affected cell type:", top_cell)
ifn_table = (
    top_res.loc[top_res["gene"].isin(IFN_GENES), ["gene", "log2FoldChange", "padj"]]
    .sort_values("padj")
    .copy()
)
ifn_table["log2FoldChange"] = ifn_table["log2FoldChange"].map(lambda x: f"{x:.2f}")
ifn_table["padj"] = ifn_table["padj"].map(lambda x: f"{x:.2e}")
display(ifn_table)
plot_volcano(top_res, top_cell)
show(FIGURE_DIR / "volcano.png")
"""
    ),
    code(
        """
cell_stats = cell_level_wilcoxon(adata_f, top_cell, [])
compare = cell_stats.merge(
    top_res[["gene", "pvalue", "padj", "log2FoldChange"]].rename(columns={"padj": "pseudobulk_padj"}),
    left_on="names",
    right_on="gene",
    how="inner",
).rename(columns={"pvals": "cell_pvalue", "pvalue": "pseudobulk_pvalue", "abs_z": "cell_abs_z"})
small = compare.loc[compare["log2FoldChange"].abs() < 0.25]
print(f"Genes compared: {len(compare):,}")
print(
    "Among genes with |pseudobulk log2FC| < 0.25, "
    f"cell-level p < 0.05 in {(small['cell_pvalue'] < 0.05).mean():.1%} of genes, "
    f"versus {(small['pseudobulk_pvalue'] < 0.05).mean():.1%} for donor-level DESeq2."
)
print(
    "Genes with cell-level p < 1e-10 but pseudobulk FDR >= 0.05:",
    int(((compare["cell_pvalue"] < 1e-10) & (compare["pseudobulk_padj"] >= 0.05)).sum()),
)
print("Largest cell-level Wilcoxon |z|:", round(float(compare["cell_abs_z"].max()), 1))
plot_pseudoreplication(compare)
show(FIGURE_DIR / "pseudoreplication.png")
"""
    ),
    md(
        """
## 10. Pathway readout for the most affected cell type

CD14+ monocytes have the largest pseudobulk response. Genes are ranked by the DESeq2 Wald statistic and tested against MSigDB Hallmark sets with preranked GSEA. The expected positive control is enrichment of interferon alpha and interferon gamma response programs. A local Hallmark GMT is used so the notebook does not depend on a live Enrichr query.
"""
    ),
    code(
        """
enrich = run_hallmark_enrichment(top_res, gmt_path)
display(enrich[["term", "nes", "fdr_q-val"]].head(10).round(4))
plot_enrichment(enrich)
show(FIGURE_DIR / "enrichment.png")
"""
    ),
    md(
        """
## 11. What a translational team should take from this run

- IFN-beta produces a strong transcriptional response, largest in CD14+ monocytes, without a large shift in the abundance of the major PBMC lineages.
- Canonical interferon-stimulated genes, including `ISG15`, `IFIT1`, `MX1`, and `STAT1`, are induced in the donor-level monocyte contrast.
- Hallmark interferon programs are the leading pathway readout.
- Two rare populations show small paired proportion differences under the marker annotation. Those differences are not confirmed by the held-out author labels, so they are not treated as evidence of abundance change.
- Donor, not cell, is the replicate. Any follow-up assay or power calculation for this design should be planned on donors.

### Limitations

- All eight donors have lupus. The contrast is stimulation versus control within donor, not lupus versus healthy.
- The GEO matrices contain no mitochondrial UMIs, so dying cells cannot be removed with a mitochondrial filter.
- Dendritic-cell and megakaryocyte estimates rest on a few hundred cells or fewer.
- Harmony changed the donor silhouette only slightly because pooling had already mixed donors inside each library.
- CellTypist is a useful automated check, but its high-level labels needed marker-based splitting of T cells and monocytes before they matched the PBMC lineages used here.
"""
    ),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
