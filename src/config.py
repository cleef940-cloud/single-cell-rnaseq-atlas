"""Shared constants for the Kang IFN-beta PBMC analysis."""

from pathlib import Path

RANDOM_SEED = 0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FIGURE_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

GEO_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl"
GEO_FILES = {
    "GSE96583_RAW.tar": f"{GEO_BASE}/GSE96583_RAW.tar",
    "GSE96583_batch2.genes.tsv.gz": f"{GEO_BASE}/GSE96583_batch2.genes.tsv.gz",
    "GSE96583_batch2.total.tsne.df.tsv.gz": f"{GEO_BASE}/GSE96583_batch2.total.tsne.df.tsv.gz",
}

HALLMARK_GMT_URL = (
    "https://maayanlab.cloud/Enrichr/geneSetLibrary"
    "?mode=text&libraryName=MSigDB_Hallmark_2020"
)

# Capture batch 2 is the IFN-beta stimulation experiment.
LIBRARIES = (
    {
        "library": "ctrl",
        "condition": "control",
        "gsm": "GSM2560248",
        "matrix": "GSM2560248_2.1.mtx.gz",
        "barcodes": "GSM2560248_barcodes.tsv.gz",
    },
    {
        "library": "stim",
        "condition": "stimulated",
        "gsm": "GSM2560249",
        "matrix": "GSM2560249_2.2.mtx.gz",
        "barcodes": "GSM2560249_barcodes.tsv.gz",
    },
)

MIN_GENES = 200
MAX_GENES = 2500
MIN_COUNTS = 500
N_HVG = 2000
N_PCS = 30
N_NEIGHBORS = 15
LEIDEN_RESOLUTIONS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
DEFAULT_RESOLUTION = 0.8
MIN_CELLS_PSEUDOBULK = 20
FDR_CUTOFF = 0.05
LFC_CUTOFF = 1.0

CONDITION_PALETTE = {
    "control": "#3B6D9A",
    "stimulated": "#C44E52",
}

CELLTYPE_ORDER = [
    "CD4 T cells",
    "CD8 T cells",
    "NK cells",
    "B cells",
    "CD14+ Monocytes",
    "FCGR3A+ Monocytes",
    "Dendritic cells",
    "Megakaryocytes",
]

CELLTYPE_PALETTE = {
    "CD4 T cells": "#4C78A8",
    "CD8 T cells": "#72B7B2",
    "NK cells": "#54A24B",
    "B cells": "#E0B33A",
    "CD14+ Monocytes": "#F58518",
    "FCGR3A+ Monocytes": "#E45756",
    "Dendritic cells": "#B279A2",
    "Megakaryocytes": "#9D755D",
    "Unassigned": "#B0B0B0",
}

# Canonical PBMC markers used for cluster scoring and the validation dotplot.
MARKER_SETS = {
    "CD4 T cells": ["IL7R", "CCR7", "LTB", "CD3D", "CD3E"],
    "CD8 T cells": ["CD8A", "CD8B", "CD3D", "CD3E"],
    "NK cells": ["GNLY", "KLRD1", "PRF1", "NCAM1", "GZMB"],
    "B cells": ["MS4A1", "CD79A", "CD79B", "CD74"],
    "CD14+ Monocytes": ["LYZ", "CD14", "S100A8", "S100A9", "VCAN"],
    "FCGR3A+ Monocytes": ["FCGR3A", "MS4A7", "LST1", "AIF1"],
    "Dendritic cells": ["FCER1A", "CLEC10A", "CD1C", "HLA-DQA1"],
    "Megakaryocytes": ["PPBP", "PF4", "GP9", "ITGA2B"],
}

DIAGNOSTIC_GENES = [
    "PPBP",
    "PF4",
    "MS4A1",
    "CD79A",
    "FCER1A",
    "CD1C",
    "LILRA4",
    "CLEC4C",
    "CD3D",
    "CD3E",
    "CD8A",
    "CD8B",
    "IL7R",
    "CCR7",
    "GNLY",
    "KLRD1",
    "NKG7",
    "LYZ",
    "CST3",
    "CD14",
    "S100A8",
    "FCGR3A",
    "MS4A7",
]

DOTPLOT_MARKERS = [
    "CD3D",
    "IL7R",
    "CCR7",
    "CD8A",
    "CD8B",
    "NKG7",
    "GNLY",
    "KLRD1",
    "MS4A1",
    "CD79A",
    "LYZ",
    "CD14",
    "S100A8",
    "FCGR3A",
    "MS4A7",
    "FCER1A",
    "LILRA4",
    "CST3",
    "PPBP",
    "PF4",
    "S100A8",
    "ISG15",
    "IFIT1",
    "MX1",
]

IFN_GENES = ["ISG15", "IFIT1", "IFIT3", "MX1", "OAS1", "STAT1", "IFI6", "IRF7"]
