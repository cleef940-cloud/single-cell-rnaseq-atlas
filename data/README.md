# Data

This analysis uses the public Kang et al. 2018 PBMC IFN-beta experiment deposited at GEO under accession [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583).

The count matrices are larger than 20 MB, so they are not committed. Run:

```bash
python scripts/download_kang.py
```

The download script fetches:

- `GSE96583_RAW.tar`
- `GSE96583_batch2.genes.tsv.gz`
- `GSE96583_batch2.total.tsne.df.tsv.gz`

and extracts the batch-2 10x matrices for GSM2560248 (control) and GSM2560249 (IFN-beta stimulated).
