# GAZE reproducibility

GAZE (Graph Attention for Zero-shot metabolite Estimation) predicts relative metabolite abundances from RNA using a metabolic graph and molecular descriptors. The main model reads reactions up to two hops from each metabolite (the multi-hop readout); GAZE with biochemical regularization is evaluated as a component. Zero-shot evaluation withholds a metabolite's abundance labels while retaining its node and descriptors in the graph.

## Start here

Use [v2026.12.07](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.12.07) and start with the [step-by-step tutorial](https://github.com/nrclaudio/gaze-reproducibility/blob/main/reproducibility/TUTORIAL.md). The release provides the compatible processed CAMP inputs, graph, gene mapping, sample splits, target lists, configurations, saved predictions, and the external-validation checkpoints of the main model and of GAZE with biochemical regularization. It includes the exact training implementations for the 49-metabolite architecture comparison, three-seed component ablations, five-fold cross-validation and RC18/RC20 evaluation, plus the matched UnitedMet LOMO code and posterior outputs.

The tutorial explains what each command does and what output to expect. Its main route is **download the files → check the reported results → optionally make predictions with a trained model**. Retraining is documented separately.

```bash
git clone https://github.com/nrclaudio/gaze-reproducibility.git
cd gaze-reproducibility
git checkout v2026.12.07
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-release.txt
python reproducibility/download.py
python reproducibility/verify.py --replay --output verification.json
```

Expected main checks: 11 configurations and 490 fits in the architecture comparison; main model on 49 LOMO targets, median Spearman 0.5713309367, median R² 0.4905117750, UnitedMet median 0.1153929657 with GAZE higher on 39/49 targets; 54 main-model ablation fits; 867 samples in five-fold cross-validation; 2,701 direct enzyme–metabolite pairs, of which 1,821 correlate more strongly with gene expression in the predictions (Spearman 0.91 across pairs); RIPTiDe activity in a median of 102 of 1,314 matched reactions; 170 fits of GAZE with biochemical regularization; CPU replay of 12 sample/checkpoint combinations for each model. The replay checks the released external checkpoints, not all LOMO weights. GAZE's per-target LOMO checkpoints are not included in this release; the corresponding predictions, hashes, configurations and retraining code are included.

The [GAZE inference package](https://github.com/nrclaudio/GAZE) supplies `GAZEPredictor`, using the same implementation and preprocessing as these checkpoints.

## Repository layout

- `reproducibility/`: frozen experiment code, download/verification tools and tutorial for the manuscript analyses. The tutorial is the entry point for current results.
- `src/`, `scripts/`, `configs/`: original architecture, modality and analysis code. `src/data` is tracked. Data defaults to `data/`; `GAZE_DATA_DIR` overrides that location, including graph merging.
- `comparison_results/`: original cached comparator outputs.
- `tests/`: original implementation tests. Focused release checks are described in the tutorial.

The original 50-target architecture comparison and five-fold modality analysis in `src/` and `configs/` use their original protocols. They are distinct from the 49-target LOMO evaluation in `reproducibility/experiments/`. Original graph-building scripts require upstream pathway and embedding inputs; the release supplies the exact graph directly, so reproducing the released evaluation does not depend on a changing external API.

## Data and attribution

CAMP includes paired measurements from multiple public studies, including tissue samples. See [Benedetti et al.](https://doi.org/10.1038/s41467-023-40217-2) and [Zenodo record 7874228](https://doi.org/10.5281/zenodo.7874228), licensed CC BY 4.0. Processed inputs are derivatives of those source data; cite the original authors. See `reproducibility/DATA_SOURCES.md` for transformations, graph provenance and comparator attribution.

RC18/RC20 are part of the assembled CAMP collection; both cohorts and 32 additional renal samples were excluded from training and epoch selection for the released external models. The 615 development samples and 220 assessment samples are explicitly identified in the split manifests. Predictions concern relative abundances; auxiliary reaction outputs are regularizers rather than independently validated biological fluxes.

Code is distributed under the MIT license. Upstream code and data retain their respective licenses.

## Saved model files

The checkpoints are in the downloadable artifact archive, rather than the Git source tree. After running `python reproducibility/download.py`, the final external-validation models are:

| Model | Checkpoint path relative to this repository |
|---|---|
| Main model (GAZE with the multi-hop readout), excluding RC18/RC20 | `reproducibility/external/runs/cohort/phase2/best_model.pt` |
| Main model, same cohort exclusions plus 20 withheld metabolite label sets | `reproducibility/external/runs/cohort_plus_targets/phase2/best_model.pt` |
| GAZE with biochemical regularization, excluding RC18/RC20 | `reproducibility/external/regularized/runs/cohort/phase2/best_model.pt` |
| GAZE with biochemical regularization, plus 20 withheld metabolite label sets | `reproducibility/external/regularized/runs/cohort_plus_targets/phase2/best_model.pt` |

The adjacent `experiment_config.json` records each configuration. The main model's training code is in `reproducibility/experiments/multihop_main`; the code for GAZE with biochemical regularization is in `reproducibility/external/regularized/code`. The `phase1` checkpoints select training duration; `phase2` checkpoints are the final refitted models used for evaluation. The compatible graph and gene mapping are in `reproducibility/external/artifacts/`.
