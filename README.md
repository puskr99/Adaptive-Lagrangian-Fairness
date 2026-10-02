# Adaptive Lagrangian Control of Long-Tail Exposure in Graph Recommendation

Code, per-run results, and figure/table scripts for the paper

> Puskar Adhikari and Chantri Polprasert. *Adaptive Lagrangian Control of
> Long-Tail Exposure in Graph Recommendation.* Submitted to *Knowledge and
> Information Systems*.

**ALF** (Adaptive Lagrangian Fairness) treats long-tail exposure as a
constraint, TailExp@10 ≥ τ, rather than as a penalty with a hand-tuned
weight. A dual variable is updated from the discrete validation TailExp by
damped, projected ascent. Its gradient comes from a separate differentiable
surrogate, so the same controller works with different surrogates:

* **ALF-S** uses a softmax soft tail-mass proxy over a sampled item pool.
* **ALF-P** uses the PopPos term of the pairwise popularity-bias loss
  PBiLoss.

Baselines are BASE (LightGCN), POP (static softmax penalty), PBiLoss (static
weight), xQuAD-B/S (post-hoc reranking) and SimGCL. The benchmarks are
MovieLens-100K, MovieLens-1M and Yelp2018; a GraphSAGE backbone is covered in
the Online Resource.

## Repository layout

```
MovieLens100K/lgcn.py     training harness + all experiments, ML-100K
MovieLens1M/lgcn.py       same, ML-1M
Yelp/lgcn.py              same, Yelp2018
*/gs.py                   GraphSAGE experiment (wrapper around lgcn.py --exp graphsage)
results/{ml100k,ml1m,yelp2018}/   per-run JSONs + aggregated CSVs behind every number in the paper
analysis/                 scripts that rebuild the paper's tables and figures from results/
figures/                  figures as they appear in the paper (Fig1-4, FigS1-S4)
scripts/download_data.sh  fetches the three datasets
```

Each `lgcn.py` is the script that produced the released results, exported
from the research notebook with its cell order unchanged. Some helper
functions are redefined further down the file, and the last definition is
the active one. The three files share the same code; they differ in the data
loader and the per-dataset settings.

## Setup

```bash
# 1. PyTorch + PyTorch Geometric for your CUDA version, then:
pip install -r requirements.txt
# 2. datasets (~60 MB)
bash scripts/download_data.sh
```

Tested with Python 3.11, PyTorch 2.x and PyG 2.x. The paper's runs used one
NVIDIA RTX 4090.

## Reproducing the paper

### A. Tables and figures from the released results (no GPU, about 1 min)

```bash
python analysis/paper_tables.py          # Tables 3-5, the Sect. 4.5 checkpoint audit, Table S14
python analysis/make_figures_csv.py  --fig-dir figures   # Fig. 1-4, Fig. S1
python analysis/make_figures_json.py --fig-dir figures   # Fig. S2-S4
```

These commands reproduce the hypervolume, matched-exposure and
target-control tables exactly, and the figures pixel for pixel.

### B. Retraining

Run the script from its dataset folder and choose one or more experiments:

```bash
cd MovieLens1M
python lgcn.py --list                  # show the available experiments
python lgcn.py --exp base              # BASE                    -> phase4_grid.csv
python lgcn.py --exp alf_s             # ALF-S target sweep      -> pareto_sweep.csv (+ alf_s_dual.csv, pareto_sweep_rule.csv)
python lgcn.py --exp alf_p             # ALF-P target sweep      -> alf_pbi_eta_1_sweep.csv
python lgcn.py --exp pop pbiloss       # static baselines        -> pop_grid.csv, pbiloss.csv
python lgcn.py --exp xquad simgcl      # xquad reranks the BASE checkpoints (run base first)
python lgcn.py --exp ablation scoring  # controller ablation, cosine vs inner-product scoring
python gs.py                           # GraphSAGE               -> graphsage.csv
```

Outputs go to `./patch_diff_out/`, with one JSON per run plus the aggregated
CSV. Runs whose JSON already exists are skipped, so an interrupted sweep
resumes where it stopped. To rebuild a CSV from the released JSONs without
training, copy `results/<dataset>/` to `<Dataset>/patch_diff_out/` and run
the same command.

Total wall-clock time for all released runs on one RTX 4090 is about 2 h for
ML-100K, 11 h for ML-1M and 47 h for Yelp2018.

On ML-100K the BASE experiment is called `base_alf` (it also trains ALF-S at
the default target), and `--exp audit` recomputes the checkpoint audit from
existing JSONs. On ML-1M and Yelp2018, BASE and POP are trained with a
500-epoch cap (`BASELINE_EPOCHS`); all other runs use up to 1000 epochs.

**Checkpoint protocol.** Every run reports the validation-rule checkpoint
(paper Sect. 4.5), with one exception: the ALF-S sweep on ML-1M and Yelp2018
reports the final training state. On those two datasets `--exp alf_s` trains
each run once and evaluates it at both checkpoints, so the released results
contain both. `pareto_sweep.csv` holds the final state used in the paper,
`pareto_sweep_rule.csv` the rule checkpoint, and `alf_s_dual.csv` both side by
side (Online Resource 1, Table S14).

**Determinism.** LightGCN runs are deterministic on a fixed GPU and software
stack; in our checks, retraining reproduced the released test metrics to at
least four decimals.
GraphSAGE uses scatter operations that are not deterministic on GPU, so
`graphsage.csv` reproduces only up to run-to-run noise.

## Main settings

| | |
|---|---|
| Backbone | LightGCN (2 layers, d = 64, cosine scoring, softmax base loss); GraphSAGE in Online Resource 1 |
| Split | MovieLens: per-user temporal leave-one-out. Yelp2018: official KGAT test split, one random training interaction per user held out for validation |
| Tail | least popular 20% of items with at least 5 training interactions; metrics at K = 10 |
| Dual update | driven by the discrete validation TailExp@10, every 20 epochs after a 50-epoch warm-up; damping β = 0.6, λ ≤ 5 |
| ALF-S | softmax tail mass over 5,000 items sampled with replacement; temperature 0.10 (MovieLens) or 0.03 (Yelp2018); fairness term every 2 epochs; η = 0.3 |
| ALF-P | PBiLoss PopPos term on every batch, η = 1.0 |
| Seeds | 42, 43, 44, 45, 46 |

The full per-dataset hyperparameters are in each script's `Config` class and
in Online Resource 1, Table S1.

## Citation

See `CITATION.cff`. The bibliographic entry will be updated on publication.

## License

Code: MIT (see `LICENSE`).

The datasets are not redistributed here:

* MovieLens is subject to the GroupLens terms of use
  (https://grouplens.org/datasets/movielens/).
* Yelp2018 is the version released with KGAT
  (https://github.com/xiangwang1223/knowledge_graph_attention_network).

## Contact

Puskar Adhikari (puskar.adhikari@alumni.ait.asia) and Chantri Polprasert
(chantri@ait.asia), Asian Institute of Technology.
