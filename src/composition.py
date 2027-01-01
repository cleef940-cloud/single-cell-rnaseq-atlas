"""Donor-level cell-type composition tests with uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def donor_proportions(adata, cell_type_key: str = "cell_type") -> pd.DataFrame:
    obs = adata.obs[["donor", "condition", cell_type_key]].copy()
    obs[cell_type_key] = obs[cell_type_key].astype(str)
    counts = (
        obs.groupby(["donor", "condition", cell_type_key], observed=True)
        .size()
        .rename("n")
        .reset_index()
    )
    donors = sorted(obs["donor"].unique())
    conditions = ["control", "stimulated"]
    cell_types = sorted(obs[cell_type_key].unique())
    full = pd.MultiIndex.from_product(
        [donors, conditions, cell_types],
        names=["donor", "condition", cell_type_key],
    )
    counts = (
        counts.set_index(["donor", "condition", cell_type_key])
        .reindex(full, fill_value=0)
        .reset_index()
    )
    totals = counts.groupby(["donor", "condition"], observed=True)["n"].transform("sum")
    counts["proportion"] = np.where(totals > 0, counts["n"] / totals, np.nan)
    return counts


def paired_composition_tests(prop: pd.DataFrame, cell_type_key: str = "cell_type") -> pd.DataFrame:
    rows = []
    for cell_type, sub in prop.groupby(cell_type_key, observed=True):
        wide = sub.pivot(index="donor", columns="condition", values="proportion")
        wide = wide.dropna()
        if wide.shape[0] < 3 or not {"control", "stimulated"}.issubset(wide.columns):
            continue
        delta = wide["stimulated"] - wide["control"]
        n = int(delta.shape[0])
        mean_delta = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low, ci_high = mean_delta - t_crit * se, mean_delta + t_crit * se
        # Wilcoxon is a sensitivity check; the t interval is the reported uncertainty.
        try:
            wilcox_stat, wilcox_p = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            wilcox_stat, wilcox_p = np.nan, 1.0
        t_stat, t_p = stats.ttest_rel(wide["stimulated"], wide["control"])
        rows.append(
            {
                "cell_type": cell_type,
                "n_donors": n,
                "mean_control": float(wide["control"].mean()),
                "mean_stimulated": float(wide["stimulated"].mean()),
                "mean_delta": mean_delta,
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "t_statistic": float(t_stat),
                "t_pvalue": float(t_p),
                "wilcoxon_statistic": float(wilcox_stat) if np.isfinite(wilcox_stat) else np.nan,
                "wilcoxon_pvalue": float(wilcox_p),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["t_padj"] = multipletests(out["t_pvalue"], method="fdr_bh")[1]
    out["wilcoxon_padj"] = multipletests(out["wilcoxon_pvalue"], method="fdr_bh")[1]
    return out.sort_values("cell_type").reset_index(drop=True)
