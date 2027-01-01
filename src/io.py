"""Download and load Kang et al. 2018 GSE96583 batch 2 counts."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from src.config import GEO_FILES, HALLMARK_GMT_URL, LIBRARIES, RAW_DIR


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def download_kang_geo(raw_dir: Path | None = None) -> Path:
    """Fetch GEO supplementary files for GSE96583 and extract batch-2 matrices."""
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in GEO_FILES.items():
        download_file(url, raw_dir / name)

    needed = []
    for lib in LIBRARIES:
        needed.extend([lib["matrix"], lib["barcodes"]])
    missing = [name for name in needed if not (raw_dir / name).exists()]
    if missing:
        with tarfile.open(raw_dir / "GSE96583_RAW.tar") as tar:
            members = [m for m in tar.getmembers() if Path(m.name).name in needed]
            tar.extractall(raw_dir, members=members)
            for member in members:
                extracted = raw_dir / member.name
                target = raw_dir / Path(member.name).name
                if extracted != target and extracted.exists():
                    extracted.replace(target)
    still_missing = [name for name in needed if not (raw_dir / name).exists()]
    if still_missing:
        raise FileNotFoundError(f"Missing GEO matrix files: {still_missing}")
    return raw_dir


def download_hallmark_gmt(dest: Path) -> Path:
    return download_file(HALLMARK_GMT_URL, dest)


def _read_library(raw_dir: Path, lib: dict, genes: pd.DataFrame) -> ad.AnnData:
    matrix = sparse.csr_matrix(mmread(raw_dir / lib["matrix"]).T)
    barcodes = pd.read_csv(raw_dir / lib["barcodes"], header=None)[0].astype(str)
    if matrix.shape[0] != len(barcodes):
        raise ValueError(f"Barcode/matrix mismatch in {lib['library']}")
    obs = pd.DataFrame(
        {
            "barcode": barcodes.to_numpy(),
            "library": lib["library"],
            "condition": lib["condition"],
            "gsm": lib["gsm"],
        },
        index=[f"{lib['library']}_{bc}" for bc in barcodes],
    )
    adata = ad.AnnData(X=matrix, obs=obs)
    adata.var_names = pd.Index(genes["ensembl"].astype(str), name="ensembl")
    adata.var["symbol"] = genes["symbol"].astype(str).to_numpy()
    return adata


def load_kang_batch2(raw_dir: Path | None = None) -> ad.AnnData:
    """Load control and stimulated 10x matrices and join demuxlet metadata.

    The GEO metadata table stores 313 stimulated barcodes with an R
    ``make.unique()`` suffix of ``-11``. Those suffixes are mapped back to
    ``-1`` before the join so that every matrix barcode finds its donor label.
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    genes = pd.read_csv(
        raw_dir / "GSE96583_batch2.genes.tsv.gz",
        sep="\t",
        header=None,
        names=["ensembl", "symbol"],
    )
    adatas = [_read_library(raw_dir, lib, genes) for lib in LIBRARIES]
    adata = ad.concat(adatas, join="inner", merge="same")
    adata.var["symbol"] = genes.set_index("ensembl").loc[adata.var_names, "symbol"].astype(str)
    adata.var["mt"] = adata.var["symbol"].str.startswith("MT-")
    adata.var["ribo"] = adata.var["symbol"].str.match(r"^RP[SL]")

    meta = pd.read_csv(
        raw_dir / "GSE96583_batch2.total.tsne.df.tsv.gz",
        sep="\t",
        index_col=0,
    )
    meta = meta.copy()
    meta["library"] = np.where(meta["stim"].eq("ctrl"), "ctrl", "stim")
    meta["barcode_raw"] = meta.index.astype(str).str.replace(r"-11$", "-1", regex=True)
    meta.index = meta["library"] + "_" + meta["barcode_raw"]
    if meta.index.duplicated().any():
        raise ValueError("Metadata join keys are not unique after barcode repair.")
    joined = adata.obs.join(
        meta[["ind", "stim", "cluster", "cell", "multiplets"]],
        how="left",
    )
    if joined["ind"].isna().any():
        n_miss = int(joined["ind"].isna().sum())
        raise ValueError(f"{n_miss} cells failed the metadata join.")
    adata.obs = joined
    adata.obs["donor"] = "donor_" + adata.obs["ind"].astype(str)
    adata.obs["author_cell_type"] = adata.obs["cell"].astype("string")
    adata.obs["demuxlet"] = adata.obs["multiplets"].astype(str)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def use_symbol_names(adata: ad.AnnData) -> ad.AnnData:
    """Switch var_names to unique gene symbols for marker lookup and plots."""
    out = adata.copy()
    out.var["ensembl"] = out.var_names.astype(str)
    symbols = out.var["symbol"].astype(str)
    symbols = symbols.where(symbols.ne("nan") & symbols.ne(""), out.var["ensembl"])
    out.var_names = pd.Index(symbols, name="gene_symbol")
    out.var_names_make_unique()
    return out
