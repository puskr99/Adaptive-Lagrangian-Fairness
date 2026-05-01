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

## 📂 Repository Structure

```
├── data/               # Datasets (processed)
├── models/             # GNN models (LightGCN, GraphSAGE)
├── training/           # Training pipeline
├── evaluation/         # Metrics and evaluation scripts
├── configs/            # Experiment configs
├── main.py             # Entry point
├── requirements.txt
└── README.md
```

---

## ▶️ Running Experiments

Example:

```bash
python main.py --dataset ml100k --model lightgcn --mode dual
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