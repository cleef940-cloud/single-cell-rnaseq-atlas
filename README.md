# IFN-beta PBMC single-cell atlas

A six-hour interferon-beta pulse changes the transcriptional state of human immune cells. For a translational team, the practical question is whether that response is a change in cell abundance, a change in gene expression within a lineage, or both, and which lineage carries the largest program. This repository answers that question on the public Kang et al. 2018 PBMC experiment with a donor-paired single-cell workflow in Python.

## Dataset

Kang HM, Subramaniam M, Targ S, et al. Multiplexed droplet single-cell RNA-sequencing using natural genetic variation. *Nature Biotechnology*. 2018;36:89-94. [doi:10.1038/nbt.4042](https://doi.org/10.1038/nbt.4042)

- GEO: [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)
- Experiment used here: capture batch 2, GSM2560248 (control) and GSM2560249 (IFN-beta, 6 hours)
- Design: PBMCs from 8 lupus donors, pooled, split by condition, demultiplexed back to donor with demuxlet
- Loaded droplets: 29,065
- Analysis set after QC: 24,230 cells and 15,654 genes
- No subsampling was required for a CPU notebook

The count matrices are downloaded from GEO at runtime. They are larger than 20 MB, so they are not committed. No Kaggle dataset is required; the Kaggle notebook only needs Internet enabled.

## Pipeline

![Analysis pipeline](figures/pipeline.png)

1. Download GEO matrices and repair 313 stimulated barcodes that GEO stored with an `make.unique()` suffix of `-11`.
2. Per-cell QC: genes detected, UMI counts, mitochondrial fraction, ribosomal fraction, demuxlet calls, and Scrublet.
3. Library-size normalisation, log transform, donor-aware highly variable genes, PCA.
4. Harmony on donor only, compared with the uncorrected embedding. Condition is not integrated away.
5. Neighbourhood graph, UMAP, and Leiden clustering with a resolution sensitivity check.
6. Marker-based annotation, CellTypist comparison, and a held-out check against the Kang author labels.
7. Donor-level cell-type proportions with paired 95% confidence intervals.
8. Pseudobulk differential expression with PyDESeq2, design `~ donor + condition`.
9. Preranked Hallmark GSEA for the most affected cell type.

## Key findings

These numbers are from the committed notebook run.

- After removing demuxlet doublets and ambiguous droplets, low-complexity cells, and residual Scrublet calls, **24,230 cells** remained (11,931 control, 12,299 stimulated).
- The deposited GEO matrices contain **0 mitochondrial UMIs** across all 13 `MT-` genes, so a mitochondrial filter was recorded and then not applied. Claiming this object is mito-filtered would be false.
- Marker annotation recovered all eight PBMC lineages and matched the held-out Kang labels for **91.9%** of cells (ARI 0.886). CellTypist `Immune_All_High`, after splitting T cells and monocytes with the same markers, matched **78.1%** of cells (ARI 0.729).
- Major lineage proportions were stable. CD14+ monocytes changed by **-1.6 percentage points** (paired 95% CI -3.7 to +0.5; BH-adjusted p = 0.22). CD4 T cells changed by **-0.3 percentage points** (95% CI -1.8 to +1.3).
- Two rare populations had small paired differences under the marker annotation: dendritic cells **+0.41 percentage points** (95% CI 0.12 to 0.70; adjusted p = 0.049) and megakaryocytes **+0.33 percentage points** (95% CI 0.17 to 0.49; adjusted p = 0.015). The same tests on the author labels did not confirm either hit at FDR < 0.05, so these are not treated as abundance findings.
- Pseudobulk DESeq2 found the largest response in **CD14+ monocytes: 2,231 genes** at FDR < 0.05 and |log2FC| >= 1 (1,258 up, 973 down). FCGR3A+ monocytes had 681 such genes; CD4 T cells had 526.
- In CD14+ monocytes, `ISG15` increased by **7.65 log2 fold** (adjusted p = 5.7e-61) and `IFIT1` by **8.59 log2 fold** (adjusted p = 1.4e-47).
- Hallmark GSEA on the monocyte ranking recovered interferon programs first: interferon gamma response NES **2.74** and interferon alpha response NES **2.74**, both at FDR < 0.001.
- Pseudoreplication check: among 2,629 monocyte genes with |log2FC| < 0.25, a cell-level Wilcoxon test called **10.8%** significant at p < 0.05, versus **1.6%** for donor-level DESeq2. Seventy-seven genes had cell-level p < 1e-10 while the donor-level FDR was at least 0.05.

![UMAP annotation](figures/umap_annotation.png)

![Marker validation](figures/marker_dotplot.png)

![Composition intervals](figures/composition_forest.png)

![Monocyte volcano](figures/volcano.png)

## Why the condition tests are donor-level

The eight donors are the biological replicates. Cells from one donor share baseline expression and the same stimulation response, so they are not independent. A cell-level test can produce extreme p-values because the sample size is thousands of correlated cells. Pseudobulk sums counts within donor, condition, and cell type, then tests the stimulation contrast with donor as a blocking factor. That keeps the unit of inference equal to the unit of replication.

Composition is handled the same way: one proportion per donor and condition, then a paired interval across donors.

## Assumptions and checks

- Mitochondrial fraction was computed and found to be identically zero. The QC decision was revised rather than silently thresholded.
- Demuxlet and Scrublet were compared. Scrublet recovered 764 of 3,169 demuxlet doublets and flagged 330 demuxlet singlets, which were removed.
- Harmony was compared with the uncorrected PCA. Donor silhouette was already near zero before correction (-0.054) and stayed near zero after Harmony (-0.057), which is expected because donors were pooled in the same wells. Condition separation was preserved (silhouette 0.108 before, 0.111 after).
- Leiden resolution was scanned from 0.2 to 1.2. Resolution 0.8 was kept so rare lineages were not merged away.
- Annotation was checked with a marker dotplot and with author labels that were not used to assign cell types.
- Composition hits were repeated on the author labels.
- Megakaryocytes had too few cells per donor-condition sample for the pseudobulk filter of 20 cells and were not tested for differential expression.

## Limitations

- Every donor has lupus. The contrast is IFN-beta versus control, not disease versus healthy.
- Six hours is an early transcriptional response, not a measure of later cell expansion or clinical effect.
- Dendritic cells and megakaryocytes are rare, so their proportion and expression estimates are less stable.
- The public matrices cannot support mitochondrial QC without reprocessing the raw reads.
- CellTypist is an automated comparator, not the primary label source, because its high-level classes do not separate CD4 from CD8 T cells or the two monocyte subsets without marker rules.

## Reproduce

Local run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_kang.py
python scripts/run_analysis.py
```

Or execute the notebook:

```bash
jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --output analysis.ipynb
```

The notebook installs missing packages, downloads GSE96583 from GEO, and writes figures to `figures/`. On Kaggle, use a CPU notebook with Internet on and upload `notebooks/analysis.ipynb`. `kaggle/kernel-metadata.json` is set up for the Kaggle API with placeholder user `KAGGLE_USERNAME`.

## Skills demonstrated

- Public scRNA-seq acquisition, barcode repair, and auditable QC
- Doublet detection with both genotype and expression methods
- Normalisation, feature selection, PCA, Harmony, UMAP, and Leiden sensitivity analysis
- Marker-based annotation with an automated CellTypist comparator and external label validation
- Donor-level composition inference with paired confidence intervals
- Pseudobulk differential expression and a direct check against cell-level pseudoreplication
- Pathway enrichment interpreted for a non-specialist translational audience
