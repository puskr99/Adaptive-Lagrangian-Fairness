# Adaptive Lagrangians for Long-Tail Fairness in Graph Recommendation

This repository contains the official implementation and experimental setup for our work on **balancing recommendation utility and exposure fairness** in graph-based recommender systems.

---

## 📌 Overview

Modern recommender systems often optimize for accuracy, leading to **popularity bias** and **unfair exposure** for long-tail items.
This project introduces a **Lagrangian-based optimization framework** to explicitly control the trade-off between:

* **Utility** (e.g., NDCG, Precision, Recall)
* **Fairness** (e.g., long-tail exposure, coverage)

Our method operates on **graph-based recommenders** and supports multiple backbones.

---

## ⚙️ Key Features

* 🔹 Utility–fairness trade-off optimization via **dual (Lagrangian) updates**
* 🔹 Supports multiple GNN backbones:

  * LightGCN
  * GraphSAGE
* 🔹 Evaluation across multiple datasets:

  * MovieLens 100K
  * MovieLens 1M
  * Yelp2018
* 🔹 Pareto analysis for fairness vs utility
* 🔹 Modular and extensible training pipeline

---

## 🏗️ Method

We formulate fairness constraints using a **dual optimization framework**, allowing dynamic adjustment of exposure constraints during training.

Core idea:

* Introduce a fairness constraint on item exposure
* Optimize using **Lagrangian multipliers**
* Learn trade-offs instead of fixing hyperparameters

---

## 📊 Evaluation Metrics

We evaluate both utility and fairness:

**Utility:**

* NDCG@K
* Precision@K
* Recall@K

**Fairness / Exposure:**

* Coverage@K
* Average Rank
* Tail Exposure

---

## ▶️ Running Experiments

Example:

```bash
cd MovieLens1M
python Exp-lgcn.py
```

```bash
cd Yelp
python Exp-gs.py
```

#### Note: All experiments files for the MoviLens100k are in ipynb format.

---

# Generate the figure
```bash
mkdir -p pareto_runs/ml100k pareto_runs/ml1m pareto_runs/yelp
cp -r MovieLens100K/pareto_lgcn_pareto_out/runs_json/   pareto_runs/ml1m/
cp -r MovieLens1M/pareto_lgcn_pareto_out/runs_json/   pareto_runs/ml1m/
cp -r Yelp/pareto_lgcn_pareto_out/runs_json/   pareto_runs/ml1m/

python make_3_panel_pareto.py --root pareto_runs --out figures/pareto_3panel
```

---

## 📈 Results

We report consistent improvements in:

* Long-tail exposure
* Coverage

with controlled trade-offs in:

* NDCG
* Recall

Pareto fronts are provided for all datasets.

---

## 🤝 Contributing

Contributions, issues, and discussions are welcome.

---

## 📬 Contact

For questions or collaboration:

* Email: puskaradhikari65@gmail.com
* GitHub: puskr99