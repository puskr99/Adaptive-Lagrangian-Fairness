# Released results

One folder per dataset (`ml100k`, `ml1m`, `yelp2018`). Each is a copy of the
`patch_diff_out/` folder that `lgcn.py` writes, so it can be dropped back in
place to regenerate any CSV without retraining (see the main README).

Every reported configuration was run with seeds 42–46. Model checkpoints
(`.pth`) are not released; each run's JSON stores the test metrics of its
reported checkpoint and its full validation history.

## Aggregated CSVs (one row per run)

| File | Method in the paper | Grid |
|---|---|---|
| `pareto_sweep.csv` | ALF-S (softmax tail-mass surrogate) | τ = 0.05–0.65 (ML-100K), 0.05–0.85 (ML-1M), 0.05–1.00 (Yelp2018) |
| `alf_pbi_eta_1_sweep.csv` | ALF-P (PBiLoss PopPos surrogate, η = 1) | τ = 0.05–0.65 / 0.05–0.85 / 0.10–0.50 |
| `pop_grid.csv` | POP (static softmax penalty) | λ ∈ {0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75} |
| `pbiloss.csv` | PBiLoss (PopPos, static weight) | w ∈ {0.05, 0.1, 0.2, 0.5, 1, 2} |
| `xquad_results.csv` | BASE (λ = 0), xQuAD-B, xQuAD-S | λ ∈ {0, 0.1, 0.3, 0.5, 0.7, 0.9} |
| `simgcl.csv` | SimGCL | a single configuration |
| `ablation.csv` | Controller ablation A1 (tail only), A2 (entropy only), A3 (both) | at the ablation target |
| `graphsage.csv` | GraphSAGE backbone: BASE and ALF-S | at the headline target |
| `phase4_grid.csv` | BASE (and ALF-S at τ = 0.10 on ML-100K) from the default-config grid | — |
| `pareto_sweep_rule.csv` | ALF-S at the validation-rule checkpoint (ML-1M, Yelp2018 only) | as `pareto_sweep.csv` |
| `alf_s_dual.csv` | ALF-S final state and rule checkpoint side by side (ML-1M, Yelp2018 only) | as `pareto_sweep.csv` |

Test columns are `ndcg_test`, `recall_test`, `coverage_test`, `tail_test`
(TailExp@10) and `gini_test`, all at K = 10. `selected_epoch` is the reported
checkpoint.

## Per-run JSONs

File names follow `<dataset>_<arm>_seed<seed>.json`:

| Arm | Meaning |
|---|---|
| `BASE` | LightGCN, no fairness term |
| `ALFsweep_t<τ>` | ALF-S at target τ, ML-100K (τ = 0.10 is `ALF`) |
| `ALFdual_t<τ>` | ALF-S at target τ, ML-1M and Yelp2018: `.json` is the rule checkpoint, `.final.json` the final training state (reported in the paper) |
| `ALFPBi_eta1_t<τ>` | ALF-P at target τ |
| `POP_lam<λ>` | POP at weight λ |
| `PBiLoss_poppos_w<w>` | PBiLoss at weight w (`PBiLoss_poppos` with no suffix means w = 0.1) |
| `SimGCL` | SimGCL |
| `A1_tail_only`, `A2_entropy_only`, `A3_combined` | ablation arms |
| `GS_BASE`, `GS_ALF` | GraphSAGE backbone |
| `score_cosine_base`, `score_inner_base` | scoring diagnostic (Table 1), cosine vs inner-product scoring |

`xquad/xquad_<dataset>_{binary,smooth}_lam<λ>_seed<seed>.json` hold the
xQuAD reranking results. `yelp_inner_reeval.json` re-evaluates the Yelp2018
inner-product BASE checkpoints (Table 1, Yelp2018 inner-product row);
`score_{cosine,inner}_base.json` on Yelp2018 are the matching aggregates. `yelp_sanity_check.json` is a single-seed
proxy check (Online Resource 1, Sect. S2).

### Top-level keys: test metrics of the reported checkpoint

`NDCG@10`, `Recall@10`, `Coverage@10`, `TailExposure@10`, `ExposureGini`,
`ExposureEntropy`, `selected_epoch`, `final_lam_tail` (terminal dual
variable), `tail_target`, `tau_proxy`, `wall_sec`, and `log_N`.

### `history`: validation metrics only, logged every 20 epochs

`epoch`, `ndcg`, `recall`, `coverage`, `gini`, `tail` (discrete validation
TailExp@10, which drives the dual update), `soft_tail` (the differentiable
surrogate), `lam_tail` and `lam_plat` (dual variables), `v_tail_hard` and
`v_plat` (constraint violations), `ent_agg_full_norm` (normalized catalogue
entropy), and `train_loss`.

## Checkpoint protocol

Every run reports the validation-rule checkpoint except the ALF-S sweep on
ML-1M and Yelp2018 (see below). The rule takes the epochs whose
validation NDCG is at least 95% of the best, plus the final epoch. Among
these it picks the one with the highest validation TailExp, but only if that
TailExp beats the best-NDCG epoch's by at least 0.01; otherwise it keeps the
best-NDCG epoch.

On ML-1M and Yelp2018, the ALF-S sweep reports the final training state
instead (paper Sect. 4.5). Each of those runs was trained once and tested at
both checkpoints, so both are released (`ALFdual_*.final.json` /
`ALFdual_*.json`). `python analysis/paper_tables.py --only audit` recomputes
the checkpoint choices from the stored histories, and `--only sensitivity`
compares the two checkpoints (Online Resource 1, Table S14).

On ML-1M and Yelp2018, BASE and POP were trained with a 500-epoch cap; all
other runs use up to 1000 epochs. GraphSAGE runs are not bit-reproducible on
GPU (non-deterministic scatter operations).
