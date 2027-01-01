"""Publication-style figures with a shared palette and labelled axes."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

from src.config import CELLTYPE_PALETTE, CONDITION_PALETTE, FIGURE_DIR

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save(fig: plt.Figure, name: str, outdir: Path | None = None) -> Path:
    outdir = Path(outdir) if outdir is not None else FIGURE_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_pipeline(outdir: Path | None = None) -> Path:
    steps = [
        "GEO\nGSE96583",
        "QC +\ndoublets",
        "Normalise\n+ HVG",
        "PCA +\nHarmony",
        "UMAP +\nLeiden",
        "Annotate\nmarkers +\nCellTypist",
        "Composition\nper donor",
        "Pseudobulk\nDESeq2",
        "Hallmark\nGSEA",
    ]
    fig, ax = plt.subplots(figsize=(12.2, 2.2))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, label in enumerate(steps):
        box = FancyBboxPatch(
            (i + 0.08, 0.22),
            0.84,
            0.56,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.0,
            edgecolor="#2F4A6D",
            facecolor="#E8EEF5",
        )
        ax.add_patch(box)
        ax.text(i + 0.5, 0.50, label, ha="center", va="center", fontsize=8.5, color="#1F2A37")
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(i + 1.05, 0.50),
                xytext=(i + 0.94, 0.50),
                arrowprops=dict(arrowstyle="->", color="#2F4A6D", lw=1.2),
            )
    ax.set_title("Analysis pipeline", loc="left", fontsize=12, pad=2)
    return _save(fig, "pipeline.png", outdir)


def plot_qc_violins(adata, outdir: Path | None = None) -> Path:
    metrics = [
        ("n_genes_by_counts", "Genes detected"),
        ("total_counts", "UMI counts"),
        ("pct_counts_mt", "Mitochondrial %"),
        ("pct_counts_ribo", "Ribosomal %"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    for ax, (col, title) in zip(axes, metrics):
        sns.violinplot(
            data=adata.obs,
            x="condition",
            y=col,
            hue="condition",
            palette=CONDITION_PALETTE,
            ax=ax,
            cut=0,
            inner="quartile",
            legend=False,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(title)
        if col == "pct_counts_mt":
            ax.text(
                0.5,
                0.55,
                "MT UMIs absent\nin GEO matrices",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#555555",
            )
    fig.suptitle("Per-cell QC metrics before filtering", y=1.03)
    fig.tight_layout()
    return _save(fig, "qc_violins.png", outdir)


def plot_qc_scatter(adata, outdir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, color, title in [
        (axes[0], "demuxlet", "Demuxlet multiplet call"),
        (axes[1], "condition", "Condition"),
    ]:
        for key, sub in adata.obs.groupby(color, observed=True):
            ax.scatter(
                sub["total_counts"],
                sub["n_genes_by_counts"],
                s=4,
                alpha=0.35,
                label=str(key),
                rasterized=True,
            )
        ax.set_xlabel("UMI counts")
        ax.set_ylabel("Genes detected")
        ax.set_title(title)
        ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    return _save(fig, "qc_scatter.png", outdir)


def plot_scrublet_scores(adata, outdir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    sns.histplot(
        data=adata.obs,
        x="doublet_score",
        hue="demuxlet",
        bins=40,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set_xlabel("Scrublet doublet score")
    ax.set_ylabel("Density")
    ax.set_title("Scrublet scores versus demuxlet labels")
    fig.tight_layout()
    return _save(fig, "scrublet_scores.png", outdir)


def plot_hvg(adata, outdir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    hv = adata.var["highly_variable"]
    ax.scatter(
        adata.var.loc[~hv, "means"],
        adata.var.loc[~hv, "dispersions_norm"],
        s=6,
        c="#C5CDD6",
        label="Other genes",
        rasterized=True,
    )
    ax.scatter(
        adata.var.loc[hv, "means"],
        adata.var.loc[hv, "dispersions_norm"],
        s=8,
        c="#C44E52",
        label="Highly variable",
        rasterized=True,
    )
    ax.set_xlabel("Mean expression")
    ax.set_ylabel("Normalised dispersion")
    ax.set_title("Highly variable genes")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "hvg.png", outdir)


def plot_pca_variance(adata, outdir: Path | None = None) -> Path:
    var = np.asarray(adata.uns["pca"]["variance_ratio"])
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(np.arange(1, len(var) + 1), np.cumsum(var), color="#3B6D9A", lw=2)
    ax.axvline(30, color="#C44E52", ls="--", lw=1, label="30 PCs used")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("PCA variance")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "pca_variance.png", outdir)


def _umap_panel(ax, adata, basis, color, palette, title, markerscale=3, legend_fontsize=7):
    coords = adata.obsm[basis]
    labels = adata.obs[color].astype(str)
    order = list(palette) if palette else sorted(labels.unique())
    for lab in order:
        mask = labels.eq(lab).to_numpy()
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=3,
            alpha=0.7,
            c=palette.get(lab, "#888888") if palette else None,
            label=lab,
            rasterized=True,
            linewidths=0,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    ax.legend(
        markerscale=markerscale,
        fontsize=legend_fontsize,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        borderaxespad=0.0,
        handletextpad=0.4,
        labelspacing=0.35,
    )


def plot_integration_umaps(adata, outdir: Path | None = None) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.6))
    donor_pal = dict(zip(sorted(adata.obs["donor"].unique()), sns.color_palette("tab10", 8)))
    _umap_panel(axes[0, 0], adata, "X_umap_uncorrected", "donor", donor_pal, "Uncorrected UMAP: donor")
    _umap_panel(axes[0, 1], adata, "X_umap", "donor", donor_pal, "Harmony UMAP: donor")
    _umap_panel(axes[1, 0], adata, "X_umap_uncorrected", "condition", CONDITION_PALETTE, "Uncorrected UMAP: condition")
    _umap_panel(axes[1, 1], adata, "X_umap", "condition", CONDITION_PALETTE, "Harmony UMAP: condition")
    fig.tight_layout()
    return _save(fig, "umap_integration.png", outdir)


def plot_umap_annotation(adata, outdir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))
    panel_kw = {"markerscale": 4.5, "legend_fontsize": 9}
    _umap_panel(axes[0], adata, "X_umap", "cell_type", CELLTYPE_PALETTE, "Consensus cell type", **panel_kw)
    _umap_panel(axes[1], adata, "X_umap", "condition", CONDITION_PALETTE, "Condition", **panel_kw)
    _umap_panel(
        axes[2],
        adata,
        "X_umap",
        "author_cell_type",
        CELLTYPE_PALETTE,
        "Author labels",
        **panel_kw,
    )
    fig.suptitle("Cell-type annotation on the Harmony UMAP", fontsize=13, y=1.02)
    fig.tight_layout()
    return _save(fig, "umap_annotation.png", outdir)


def plot_resolution(sensitivity: pd.DataFrame, chosen: float, outdir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].plot(sensitivity["resolution"], sensitivity["n_clusters"], marker="o", color="#3B6D9A")
    axes[0].axvline(chosen, color="#444444", ls="--", lw=1, label=f"Chosen = {chosen}")
    axes[0].set_xlabel("Leiden resolution")
    axes[0].set_ylabel("Number of clusters")
    axes[0].set_title("Cluster count")
    axes[0].legend()
    axes[1].plot(sensitivity["resolution"], sensitivity["ari_vs_author"], marker="s", color="#C44E52")
    axes[1].axvline(chosen, color="#444444", ls="--", lw=1)
    axes[1].set_xlabel("Leiden resolution")
    axes[1].set_ylabel("ARI versus author labels")
    axes[1].set_title("Agreement with author labels")
    fig.suptitle("Leiden resolution sensitivity", y=1.03)
    fig.tight_layout()
    return _save(fig, "leiden_resolution.png", outdir)


def plot_marker_dotplot(adata, markers, groupby="cell_type", outdir: Path | None = None) -> Path:
    present = [g for g in markers if g in adata.raw.var_names]
    dp = sc.pl.dotplot(
        adata,
        present,
        groupby=groupby,
        standard_scale="var",
        title="Canonical markers by annotated cell type",
        figsize=(12.8, 4.4),
        show=False,
        return_fig=True,
    )
    outdir = Path(outdir) if outdir is not None else FIGURE_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "marker_dotplot.png"
    # Scanpy's default canvas leaves a large empty band above the dots.
    axes = dp.get_axes()
    fig = axes["mainplot_ax"].figure
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close("all")
    return path


def plot_annotation_heatmap(adata, outdir: Path | None = None) -> Path:
    tab = pd.crosstab(
        adata.obs["cell_type"].astype(str),
        adata.obs["author_cell_type"].astype(str),
        normalize="index",
    )
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    sns.heatmap(tab, cmap="Blues", annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Row fraction"})
    ax.set_xlabel("Author label")
    ax.set_ylabel("Consensus annotation")
    ax.set_title("Annotation agreement with Kang et al. labels")
    fig.tight_layout()
    return _save(fig, "annotation_agreement.png", outdir)


def plot_composition(prop: pd.DataFrame, tests: pd.DataFrame, outdir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    order = [c for c in CELLTYPE_PALETTE if c in set(prop["cell_type"])]
    sns.boxplot(
        data=prop,
        x="cell_type",
        y="proportion",
        hue="condition",
        order=order,
        palette=CONDITION_PALETTE,
        ax=ax,
        fliersize=0,
    )
    sns.stripplot(
        data=prop,
        x="cell_type",
        y="proportion",
        hue="condition",
        order=order,
        palette=CONDITION_PALETTE,
        dodge=True,
        ax=ax,
        size=4,
        alpha=0.8,
        legend=False,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Donor-level proportion")
    ax.set_title("Cell-type composition by condition")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return _save(fig, "composition.png", outdir)


def plot_composition_forest(tests: pd.DataFrame, outdir: Path | None = None) -> Path:
    df = tests.sort_values("mean_delta")
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    y = np.arange(len(df))
    ax.axvline(0, color="#888888", lw=1)
    ax.errorbar(
        df["mean_delta"],
        y,
        xerr=[df["mean_delta"] - df["ci95_low"], df["ci95_high"] - df["mean_delta"]],
        fmt="o",
        color="#3B6D9A",
        ecolor="#3B6D9A",
        capsize=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["cell_type"])
    ax.set_xlabel("Stimulated − control proportion (mean, 95% CI)")
    ax.set_title("Paired composition differences")
    fig.tight_layout()
    return _save(fig, "composition_forest.png", outdir)


def plot_volcano(results: pd.DataFrame, cell_type: str, outdir: Path | None = None) -> Path:
    from adjustText import adjust_text

    df = results.dropna(subset=["padj", "log2FoldChange"]).copy()
    df["neglog10"] = -np.log10(df["padj"].clip(lower=1e-300))
    n_up = int((df["significant"] & (df["log2FoldChange"] > 0)).sum())
    n_down = int((df["significant"] & (df["log2FoldChange"] < 0)).sum())
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ns = ~df["significant"]
    up = df["significant"] & (df["log2FoldChange"] > 0)
    down = df["significant"] & (df["log2FoldChange"] < 0)
    ax.scatter(
        df.loc[ns, "log2FoldChange"],
        df.loc[ns, "neglog10"],
        s=8,
        c="#C5CDD6",
        rasterized=True,
        label="Not significant",
    )
    ax.scatter(
        df.loc[up, "log2FoldChange"],
        df.loc[up, "neglog10"],
        s=10,
        c="#C44E52",
        rasterized=True,
        label=f"Up in stimulated (n={n_up:,})",
    )
    ax.scatter(
        df.loc[down, "log2FoldChange"],
        df.loc[down, "neglog10"],
        s=10,
        c="#3B6D9A",
        rasterized=True,
        label=f"Down in stimulated (n={n_down:,})",
    )
    ax.axvline(1, color="#888888", ls="--", lw=0.8)
    ax.axvline(-1, color="#888888", ls="--", lw=0.8)
    ax.axhline(-np.log10(0.05), color="#888888", ls="--", lw=0.8)

    labeled = df.loc[df["significant"]].copy()
    labeled["score"] = labeled["log2FoldChange"].abs() * labeled["neglog10"]
    labeled = labeled.nlargest(10, "score")
    texts = [
        ax.text(row.log2FoldChange, row.neglog10, row.gene, fontsize=8, color="#1F2A37")
        for row in labeled.itertuples()
    ]
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + 1.4)
    adjust_text(
        texts,
        ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6},
        expand=(1.3, 1.45),
        force_text=(0.8, 1.0),
        force_static=(0.4, 0.6),
        lim=400,
    )

    ax.set_xlabel("log2 fold change (stimulated / control)")
    ax.set_ylabel("−log10 adjusted p-value")
    ax.set_title(
        f"Pseudobulk DE: {cell_type}\n"
        f"{n_up:,} up and {n_down:,} down at FDR < 0.05 and |log2FC| ≥ 1",
        fontsize=11,
    )
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.tight_layout()
    return _save(fig, "volcano.png", outdir)


def plot_de_counts(summary: pd.DataFrame, outdir: Path | None = None) -> Path:
    df = summary.loc[~summary["skipped"].astype(bool)].sort_values("n_significant", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.barh(df["cell_type"], df["n_significant"], color="#3B6D9A")
    ax.set_xlabel("Genes with FDR < 0.05 and |log2FC| ≥ 1")
    ax.set_title("IFN-beta response size by cell type")
    fig.tight_layout()
    return _save(fig, "de_counts.png", outdir)


def plot_enrichment(enrich: pd.DataFrame, outdir: Path | None = None) -> Path:
    df = enrich.copy()
    term_col = "term" if "term" in df.columns else df.columns[0]
    nes_col = "nes" if "nes" in df.columns else [c for c in df.columns if "nes" in c][0]
    fdr_col = "fdr_q-val" if "fdr_q-val" in df.columns else [c for c in df.columns if "fdr" in c][0]
    df[nes_col] = pd.to_numeric(df[nes_col], errors="coerce")
    df[fdr_col] = pd.to_numeric(df[fdr_col], errors="coerce")
    sig = df.loc[df[fdr_col] < 0.05]
    if sig.empty:
        sig = df.nsmallest(10, fdr_col)
    top = sig.reindex(sig[nes_col].abs().sort_values(ascending=False).index).head(12)
    top = top.sort_values(nes_col)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    colors = ["#C44E52" if v > 0 else "#3B6D9A" for v in top[nes_col]]
    ax.barh(top[term_col].str.replace("HALLMARK_", "", regex=False), top[nes_col], color=colors)
    ax.axvline(0, color="#888888", lw=1)
    ax.set_xlabel("Normalised enrichment score")
    ax.set_title("Hallmark GSEA, most affected cell type")
    fig.tight_layout()
    return _save(fig, "enrichment.png", outdir)


def plot_pseudoreplication(compare: pd.DataFrame, outdir: Path | None = None) -> Path:
    small = compare.loc[compare["log2FoldChange"].abs() < 0.25]
    rates = pd.DataFrame(
        {
            "test": ["Cell-level Wilcoxon", "Pseudobulk DESeq2"],
            "fraction_p_lt_0.05": [
                float((small["cell_pvalue"] < 0.05).mean()),
                float((small["pseudobulk_pvalue"] < 0.05).mean()),
            ],
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    axes[0].bar(rates["test"], rates["fraction_p_lt_0.05"], color=["#C44E52", "#3B6D9A"])
    axes[0].set_ylim(0, max(0.15, rates["fraction_p_lt_0.05"].max() * 1.25))
    axes[0].set_ylabel("Fraction of genes with p < 0.05")
    axes[0].set_title("Genes with |log2FC| < 0.25")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].scatter(
        compare["cell_abs_z"],
        -np.log10(compare["pseudobulk_pvalue"].clip(lower=1e-300)),
        s=12,
        c="#3B6D9A",
        alpha=0.55,
        rasterized=True,
    )
    axes[1].set_xlabel("Cell-level |z| from Wilcoxon")
    axes[1].set_ylabel("Pseudobulk −log10 p")
    axes[1].set_title("Same genes, two units of analysis")
    fig.suptitle("Cell-level tests treat thousands of correlated cells as replicates", y=1.03)
    fig.tight_layout()
    return _save(fig, "pseudoreplication.png", outdir)
