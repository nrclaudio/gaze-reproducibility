"""Scoring rules carried over unchanged from the earlier transfer review and the pathway cross-validation."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

GROUPS = ('pooled_secondary', 'RC18', 'RC18_Normal_descriptive', 'RC18_Tumor_descriptive',
          'RC20', 'RC20_Normal_descriptive', 'RC20_Tumor_descriptive')
EXCLUDED_PATHWAYS = ('isolated', 'transport_reactions', 'protein_degradation')


def calculate(y, p):
    """Per-target metrics of the RC18/RC20 review (audit_completed_run.py)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    good = np.isfinite(y)
    y, p = y[good], p[good]
    assert np.isfinite(p).all()
    result = dict(n_observed=len(y), pearson_r=np.nan, spearman_r=np.nan, r2=np.nan, rmse=np.nan)
    if len(y) >= 3:
        mse = np.mean((y - p)**2)
        result['rmse'] = np.sqrt(mse)
        if np.ptp(y) > 0:
            result['r2'] = 1 - mse / np.mean((y - y.mean())**2)
            if np.ptp(p) > 0:
                result['pearson_r'] = np.corrcoef(y, p)[0, 1]
                result['spearman_r'] = np.corrcoef(rankdata(y), rankdata(p))[0, 1]
    return result


def group_mask(group, cohort, tissue):
    if group == 'pooled_secondary': return np.ones(len(cohort), dtype=bool)
    use = np.asarray(cohort) == group.split('_')[0]
    if '_Tumor_' in group: use &= np.asarray(tissue) == 'Tumor'
    if '_Normal_' in group: use &= np.asarray(tissue) == 'Normal'
    return use


def external_metrics(mode, y, p, nodes, features, cohort, tissue, keep=None):
    """One row per group and metabolite, in the layout of recomputed_per_target_metrics.csv."""
    rows = []
    columns = range(len(nodes)) if keep is None else [int(np.flatnonzero(nodes == n).item()) for n in keep]
    for group in GROUPS:
        use = group_mask(group, cohort, tissue)
        for j in columns:
            rows.append(dict(mode=mode, evaluation='evaluation_primary', group=group, node_idx=int(nodes[j]),
                             feature=str(features[j]), n_samples=int(use.sum()), **calculate(y[use, j], p[use, j])))
    return pd.DataFrame(rows)


def external_summary(frame):
    out = []
    for (mode, evaluation, group), rows in frame.groupby(['mode', 'evaluation', 'group'], sort=False):
        out.append(dict(mode=mode, evaluation=evaluation, group=group, targets_scored=int(rows.pearson_r.count()),
            median_pearson=rows.pearson_r.median(), median_spearman=rows.spearman_r.median(), median_r2=rows.r2.median(),
            median_rmse=rows.rmse.median(), positive_r2_targets=int((rows.r2 > 0).sum()),
            targets_pearson_above_0_3=int((rows.pearson_r > 0.3).sum()),
            median_pearson_at_least_10_observations=rows.loc[rows.n_observed >= 10, 'pearson_r'].median(),
            targets_with_at_least_10_observations=int(rows.loc[rows.n_observed >= 10, 'pearson_r'].notna().sum())))
    return pd.DataFrame(out)


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0: return 0.
    r = float(spearmanr(a, b).statistic)
    assert np.isclose(r, np.corrcoef(rankdata(a), rankdata(b))[0, 1], atol=1e-12)
    return r


def per_metabolite(truth, prediction, features, nodes):
    """Per-metabolite cross-validation scores of the pathway analysis (at least ten observations, variable truth)."""
    rows = []
    for j, (feature, node) in enumerate(zip(features, nodes)):
        ok = np.isfinite(truth[:, j]); y = truth[ok, j]; v = prediction[ok, j]
        valid = len(y) >= 10 and np.ptp(y) > 0
        rows.append(dict(feature=str(feature), node=int(node), n=int(ok.sum()), scorable=bool(valid),
            constant_prediction=bool(np.ptp(v) == 0) if len(v) else False,
            spearman=rho(y, v) if valid else np.nan,
            r2=float(1 - ((y - v)**2).sum() / ((y - y.mean())**2).sum()) if valid else np.nan))
    return pd.DataFrame(rows)


def pathway_summary(membership):
    pathways = membership.loc[membership.scorable].groupby('pathway').agg(targets=('feature', 'size'),
        mean_spearman=('spearman', 'mean'), median_spearman=('spearman', 'median')).reset_index()
    pathways['eligible'] = pathways.targets.ge(3) & ~pathways.pathway.isin(EXCLUDED_PATHWAYS)
    return pathways
