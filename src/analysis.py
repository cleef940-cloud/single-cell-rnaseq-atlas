"""Normalisation, integration, clustering, and annotation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import (
    CELLTYPE_ORDER,
    DEFAULT_RESOLUTION,
    DIAGNOSTIC_GENES,
    LEIDEN_RESOLUTIONS,
    MARKER_SETS,
    N_HVG,
    N_NEIGHBORS,
    N_PCS,
    RANDOM_SEED,
)


def normalize_and_hvg(adata: AnnData) -> AnnData:
    adata = adata.copy()
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=N_HVG,
        flavor="seurat",
        batch_key="donor",
        subset=False,
    )
    return adata


def run_pca(adata: AnnData) -> AnnData:
    adata = adata.copy()
    sc.pp.pca(
        adata,
        n_comps=50,
        mask_var="highly_variable",
        svd_solver="arpack",
        random_state=RANDOM_SEED,
    )
    return adata


def run_harmony(adata: AnnData, key: str = "donor") -> AnnData:
    """Correct donor structure in PCA space.

    harmonypy 2.x returns Z_corr with shape (n_pcs, n_cells). Older releases
    returned (n_cells, n_pcs). Both layouts are accepted here.
    """
    import harmonypy

    adata = adata.copy()
    harmony_out = harmonypy.run_harmony(
        adata.obsm["X_pca"],
        adata.obs,
        key,
        random_state=RANDOM_SEED,
        verbose=False,
    )
    corrected = np.asarray(harmony_out.Z_corr)
    if corrected.shape[0] == adata.n_obs:
        adata.obsm["X_pca_harmony"] = corrected
    elif corrected.shape[1] == adata.n_obs:
        adata.obsm["X_pca_harmony"] = corrected.T
    else:
        raise ValueError(f"Unexpected Harmony shape: {corrected.shape}")
    return adata


def neighbor_umap(adata: AnnData, use_rep: str, key_added: str | None = None) -> AnnData:
    sc.pp.neighbors(
        adata,
        n_neighbors=N_NEIGHBORS,
        n_pcs=N_PCS,
        use_rep=use_rep,
        random_state=RANDOM_SEED,
        key_added=key_added,
    )
    umap_key = "X_umap" if key_added is None else f"X_umap_{key_added}"
    sc.tl.umap(adata, random_state=RANDOM_SEED, neighbors_key=key_added)
    if key_added is not None:
        adata.obsm[umap_key] = adata.obsm["X_umap"].copy()
    return adata


def donor_mixing_score(adata: AnnData, rep: str, label: str = "donor") -> float:
    """Silhouette of donor labels. Lower means donors are better mixed."""
    sample = min(4000, adata.n_obs)
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(adata.n_obs, size=sample, replace=False)
    values = adata.obsm[rep][idx, :N_PCS]
    labels = adata.obs[label].to_numpy()[idx]
    return float(silhouette_score(values, labels, metric="euclidean"))


def condition_separation(adata: AnnData, rep: str) -> float:
    sample = min(4000, adata.n_obs)
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(adata.n_obs, size=sample, replace=False)
    values = adata.obsm[rep][idx, :N_PCS]
    labels = adata.obs["condition"].to_numpy()[idx]
    return float(silhouette_score(values, labels, metric="euclidean"))


def leiden_sensitivity(adata: AnnData, resolutions=LEIDEN_RESOLUTIONS) -> pd.DataFrame:
    rows = []
    previous = None
    for res in resolutions:
        key = f"leiden_{res:.1f}"
        sc.tl.leiden(
            adata,
            resolution=res,
            key_added=key,
            random_state=RANDOM_SEED,
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
        labels = adata.obs[key].astype(str)
        ari_author = adjusted_rand_score(adata.obs["author_cell_type"].astype(str), labels)
        ari_prev = (
            adjusted_rand_score(previous, labels) if previous is not None else np.nan
        )
        rows.append(
            {
                "resolution": res,
                "n_clusters": int(labels.nunique()),
                "ari_vs_author": ari_author,
                "ari_vs_previous": ari_prev,
            }
        )
        previous = labels
    return pd.DataFrame(rows)


def choose_resolution(sensitivity: pd.DataFrame) -> float:
    """Keep a resolution that can split rare PBMC lineages.

    ARI against the eight author labels peaks at very low resolution because
    extra clusters are penalised even when they recover CD8 T cells,
    dendritic cells, and megakaryocytes. Those populations are required for
    annotation, so the default is used whenever it yields at least 12 clusters.
    """
    row = sensitivity.loc[sensitivity["resolution"].eq(DEFAULT_RESOLUTION)]
    if not row.empty and int(row["n_clusters"].iloc[0]) >= 12:
        return float(DEFAULT_RESOLUTION)
    eligible = sensitivity.loc[sensitivity["n_clusters"] >= 12]
    if eligible.empty:
        return float(sensitivity.sort_values("n_clusters").iloc[-1]["resolution"])
    return float(eligible.sort_values("resolution").iloc[0]["resolution"])


def score_marker_sets(adata: AnnData) -> AnnData:
    for cell_type, genes in MARKER_SETS.items():
        present = [g for g in genes if g in adata.raw.var_names]
        key = "score_" + cell_type.replace(" ", "_").replace("+", "pos")
        if present:
            sc.tl.score_genes(adata, present, score_name=key, random_state=RANDOM_SEED)
        else:
            adata.obs[key] = 0.0
    return adata


def _mean_expression(adata: AnnData, genes: list[str], cluster_key: str) -> pd.DataFrame:
    present = [g for g in genes if g in adata.raw.var_names]
    frame = sc.get.obs_df(adata, keys=present + [cluster_key], use_raw=True)
    return frame.groupby(cluster_key, observed=True)[present].mean()


def _gene(row: pd.Series, name: str) -> float:
    return float(row[name]) if name in row.index and pd.notna(row[name]) else 0.0


def assign_cluster_by_markers(means: pd.Series) -> str:
    """Assign a Leiden cluster from mean marker expression.

    Cluster means are more stable than per-cell thresholds in this dataset
    because IFN-beta shifts monocyte markers and droplet data contain ambient
    PPBP. CD8 T cells and NK cells are split later at the cell level.
    """
    g = lambda name: _gene(means, name)

    if g("PPBP") >= 2.0 or g("PF4") >= 2.0:
        return "Megakaryocytes"
    if g("MS4A1") >= 0.5 or g("CD79A") >= 0.5:
        return "B cells"
    if g("FCER1A") >= 0.25 or g("LILRA4") >= 0.25 or g("CLEC4C") >= 0.2:
        return "Dendritic cells"
    if g("CD3D") >= 0.8 and g("IL7R") >= 0.6 and g("CD8A") < 0.35:
        return "CD4 T cells"
    if g("GNLY") >= 1.5 and g("NKG7") >= 1.5:
        return "cytotoxic"
    if g("LYZ") >= 1.0 or g("CST3") >= 1.0:
        if g("S100A8") < 0.25 and g("FCGR3A") < 0.4 and g("CD3D") < 0.4:
            return "Dendritic cells"
        if g("S100A8") >= 0.7:
            return "CD14+ Monocytes"
        return "FCGR3A+ Monocytes"
    if g("CD3D") >= 0.5:
        return "CD4 T cells"
    return "Unassigned"


def annotate_clusters_by_markers(adata: AnnData, cluster_key: str) -> pd.DataFrame:
    """Cluster-level marker annotation, with a CD3 split inside cytotoxic clusters."""
    means = _mean_expression(adata, DIAGNOSTIC_GENES, cluster_key)
    cluster_label = means.apply(assign_cluster_by_markers, axis=1)
    labels = adata.obs[cluster_key].map(cluster_label).astype(str)

    present = [g for g in ["CD3D", "CD3E", "CD8A"] if g in adata.raw.var_names]
    expr = sc.get.obs_df(adata, keys=present, use_raw=True)
    cytotoxic = labels.eq("cytotoxic")
    cd8 = (expr.get("CD3D", 0) >= 0.4) | (expr.get("CD3E", 0) >= 0.4) | (expr.get("CD8A", 0) >= 0.3)
    labels.loc[cytotoxic & cd8.to_numpy()] = "CD8 T cells"
    labels.loc[cytotoxic & ~cd8.to_numpy()] = "NK cells"

    adata.obs["marker_cell_type"] = labels.to_numpy()
    out = means.copy()
    out["marker_cell_type"] = cluster_label
    out["n_cells"] = adata.obs[cluster_key].value_counts()
    return out


def map_celltypist_to_lineage(label: str) -> str:
    text = str(label).lower()
    rules = [
        ("Megakaryocytes", ["megakaryocyte", "platelet"]),
        ("Dendritic cells", ["dendritic", "dc", "pdc", "asdc"]),
        ("B cells", ["b cell", "b cells", "plasma", "plasmablast"]),
        ("NK cells", ["nk", "ilc"]),
        ("CD8 T cells", ["cd8", "cytotoxic t", "mait"]),
        ("CD4 T cells", ["cd4", "treg", "t helper", "t cells", "t cell"]),
        ("Monocytes", ["monocyte", "macrophage", "cd14", "cd16"]),
    ]
    for lineage, keys in rules:
        if any(k in text for k in keys):
            return lineage
    return "Unassigned"


def refine_celltypist_lineage(adata: AnnData) -> AnnData:
    """Split CellTypist T-cell and monocyte calls with the same marker rules."""
    present = [g for g in ["CD8A", "CD8B", "S100A8", "FCGR3A", "CD14"] if g in adata.raw.var_names]
    expr = sc.get.obs_df(adata, keys=present, use_raw=True)
    refined = []
    for label, (_, row) in zip(adata.obs["celltypist_lineage"].astype(str), expr.iterrows()):
        if label == "T cells" or label == "CD4 T cells":
            if _gene(row, "CD8A") >= 0.35 or _gene(row, "CD8B") >= 0.25:
                refined.append("CD8 T cells")
            else:
                refined.append("CD4 T cells")
        elif label == "Monocytes":
            if _gene(row, "S100A8") >= 0.7 or (
                _gene(row, "CD14") >= 0.8 and _gene(row, "FCGR3A") < 1.8
            ):
                refined.append("CD14+ Monocytes")
            else:
                refined.append("FCGR3A+ Monocytes")
        else:
            refined.append(label)
    adata.obs["celltypist_lineage"] = refined
    return adata


def run_celltypist(adata: AnnData) -> AnnData:
    import logging

    import celltypist
    from celltypist import models

    logging.getLogger("celltypist").setLevel(logging.ERROR)
    models.download_models(model="Immune_All_High.pkl", force_update=False)
    model = models.Model.load("Immune_All_High.pkl")
    # CellTypist expects log1p-normalised expression with gene symbols.
    predictions = celltypist.annotate(
        adata,
        model=model,
        majority_voting=True,
        over_clustering="leiden",
    )
    labels = predictions.predicted_labels
    adata.obs["celltypist_raw"] = labels["majority_voting"].astype(str).to_numpy()
    adata.obs["celltypist_lineage"] = adata.obs["celltypist_raw"].map(map_celltypist_to_lineage)
    adata.obs["celltypist_confidence"] = predictions.probability_matrix.max(axis=1).to_numpy()
    return refine_celltypist_lineage(adata)


def consensus_annotation(adata: AnnData, cluster_key: str, cluster_map: pd.DataFrame) -> AnnData:
    # Marker labels are already stored per cell by annotate_clusters_by_markers.
    vote = (
        adata.obs.groupby(cluster_key, observed=True)["celltypist_lineage"]
        .agg(lambda s: s.value_counts().index[0])
    )
    adata.obs["celltypist_cluster"] = adata.obs[cluster_key].map(vote).astype(str)
    marker = adata.obs["marker_cell_type"].astype(str)
    celltypist = adata.obs["celltypist_lineage"].astype(str)
    # Marker labels are the primary atlas annotation. CellTypist is retained
    # as an independent automated comparison and fills only unassigned cells.
    consensus = marker.copy()
    unresolved = marker.eq("Unassigned") & celltypist.ne("Unassigned")
    consensus.loc[unresolved] = celltypist.loc[unresolved]
    adata.obs["cell_type"] = consensus
    present = [c for c in CELLTYPE_ORDER if c in set(adata.obs["cell_type"])]
    adata.obs["cell_type"] = pd.Categorical(adata.obs["cell_type"], categories=present)
    return adata


def annotation_agreement(adata: AnnData) -> pd.DataFrame:
    rows = []
    pairs = [
        ("marker_cell_type", "author_cell_type"),
        ("celltypist_lineage", "author_cell_type"),
        ("cell_type", "author_cell_type"),
        ("marker_cell_type", "celltypist_lineage"),
    ]
    for a, b in pairs:
        left = adata.obs[a].astype(str)
        right = adata.obs[b].astype(str)
        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "accuracy": float((left == right).mean()),
                "ari": float(adjusted_rand_score(left, right)),
                "n": int(len(left)),
            }
        )
    return pd.DataFrame(rows)
