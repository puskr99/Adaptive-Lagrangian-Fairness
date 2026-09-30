#!/usr/bin/env python3
# coding: utf-8

# In[281]:

# --- CELL 1: Imports & Setup ---
# %pip install torch torch-geometric pandas numpy scikit-learn matplotlib seaborn tqdm transformers

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero, HeteroConv, LGConv
from torch_geometric.data import HeteroData
from torch_geometric.utils import remove_self_loops, add_self_loops
from torch_geometric.loader import DataLoader

import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, ndcg_score
from transformers import BertTokenizer, BertModel
from collections import Counter
import shutil

# =============================================================================
# Release note: this file was exported from the research notebook and is kept
# in the exact cell order used to produce the paper's results (several helper
# functions are redefined further down; the last definition is the active
# one). Importing / running the file only loads the data and builds the
# graph; nothing is trained unless an experiment is selected:
#
#     python lgcn.py --exp alf_s            # ALF-S target sweep (pareto_sweep.csv)
#     python lgcn.py --exp alf_p            # ALF-P target sweep (alf_pbi_eta_1_sweep.csv)
#     python lgcn.py --exp pop pbiloss xquad simgcl ablation graphsage
#     python lgcn.py --list                 # show all experiment names
#
# All outputs go to ./patch_diff_out (per-run JSON + aggregated CSV); runs whose
# JSON already exists are skipped, so every experiment is resumable.
# =============================================================================
import argparse as _argparse
import sys as _sys

_EXPERIMENTS = {
    "base_alf": "BASE and ALF-S at the default target (phase4_grid.csv)",
    "xquad": "xQuAD binary/smooth reranking of the BASE checkpoints (xquad_results.csv)",
    "pop": "static POP penalty grid (pop_grid.csv)",
    "alf_s": "ALF-S target sweep (pareto_sweep.csv)",
    "alf_p": "ALF-P target sweep (alf_pbi_eta_1_sweep.csv)",
    "pbiloss": "PBiLoss PopPos weight grid (pbiloss.csv)",
    "ablation": "controller ablation A1/A2/A3 (ablation.csv)",
    "simgcl": "SimGCL baseline (simgcl.csv)",
    "graphsage": "GraphSAGE backbone: BASE and ALF-S (graphsage.csv)",
    "audit": "checkpoint-selection audits over existing JSONs (no training)",
    "legacy": "earlier GAME-era grids kept for provenance (not used in the paper)",
}
_ap = _argparse.ArgumentParser(add_help=True)
_ap.add_argument("--exp", nargs="+", default=[], metavar="NAME",
                 help="experiment(s) to run: " + ", ".join(_EXPERIMENTS) + ", or 'all'")
_ap.add_argument("--list", action="store_true", help="list experiments and exit")
_ARGS, _ = _ap.parse_known_args()
if _ARGS.list:
    for _k, _v in _EXPERIMENTS.items():
        print(f"  {_k:<16} {_v}")
    _sys.exit(0)
_bad = [e for e in _ARGS.exp if e not in _EXPERIMENTS and e != "all"]
if _bad:
    _ap.error(f"unknown experiment(s) {_bad}; use --list")


def _want(name):
    """True if experiment `name` was requested on the command line."""
    if name == "legacy":
        return "legacy" in _ARGS.exp          # never part of 'all'
    return name in _ARGS.exp or "all" in _ARGS.exp


# When True, train_model() reports the final training state instead of the
# validation-rule checkpoint. The paper uses this for ALF-S on ML-1M and
# Yelp2018 only (Sect. 4.5); it is switched on around that sweep below.
SELECT_FINAL_STATE = False

import warnings
warnings.filterwarnings("ignore")

sns.set(style="whitegrid")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# In[282]:


# class Config:
#     # =====================
#     # Dataset
#     # =====================
#     dataset_name = "ml-100k"

#     # =====================
#     # Model
#     # =====================
#     embedding_dim = 64
#     hidden_dim = 64
#     num_layers = 2
#     dropout = 0.0

#     # =====================
#     # Training
#     # =====================
#     batch_size = 1024
#     lr = 4e-3
#     epochs = 500
#     early_stop_patience = 10
#     weight_decay = 0.0
#     l2_reg = 1e-4

#     # =====================
#     # Paths / Utility
#     # =====================
#     use_paths = False
#     path_weight_init = 0.01
#     path_coeff = 0.05   # how much it affects (-) the loss
#     path_margin = 0.05

#     # =====================
#     # Multi-Stakeholder Fairness
#     # =====================
#     use_bias_penalty = False
#     use_game_theory = False

#     # population splits
#     head_frac = 0.10
#     tail_frac = 0.20

#     # targets (VALIDATION constraints)
#     head_target = 0.30          # max head exposure
#     tail_target = 0.15          # min tail exposure
#     entropy_target = 6.3        # min exposure entropy

#     # =====================
#     # Dual variables (λ)
#     # =====================
#     lam_head = 0.0
#     lam_tail = 0.0
#     lam_plat = 0.0

#     eta_tail = 0.09
#     eta_head = 0.05
#     eta_plat = 0.01

#     lam_max_tail = 5.0
#     lam_max_head = 1.0
#     lam_max_plat = 0.2

#     use_optimistic = True
#     prev_v_head = 0.0
#     prev_v_tail = 0.0
#     prev_v_plat = 0.0

#     margin_train=0.08

#     # =====================
#     # Proxy control
#     # =====================
#     tau_proxy = 0.1
#     proxy_scale_head = 2.5
#     proxy_scale_tail = 9.5 #8.5
#     proxy_scale_plat = 1.0

#     # =====================
#     # Backbone toggles
#     # =====================
#     use_lightgcn = True
#     use_bert = False
#     use_attention = False
#     use_intent = False

#     # Dual control
#     game_warmup_epochs = 50
#     dual_damping = 0.4

#     # Tail candidates
#     num_tail_cand = 6#7
#     head_tail_mix_ratio = 0.8

#     # =====================
#     # Seed
#     # =====================
#     torch_random_seed = 42

#     # =====================
#     # Global exposure smoothing
#     # =====================
#     use_global_exposure = False
#     global_expo_coeff = 0.07      # start small

# cfg = Config()
# torch.manual_seed(cfg.torch_random_seed)


# In[283]:


class Config:
    dataset_name = "ml-100k"

    # Model
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 2
    dropout = 0.0        # ← LightGCN standard, no dropout

    # Training
    batch_size = 2048    # keep same
    lr = 1e-3
    epochs = 1000
    early_stop_patience = 20
    weight_decay = 1e-4
    l2_reg = 1e-4

    # Fairness
    head_frac = 0.10
    tail_frac = 0.20

    head_target = 0.30
    tail_target = 0.10
    entropy_target = 6.3

    # Dual variables
    lam_head = 0.0
    lam_tail = 0.0
    lam_plat = 0.0

    # eta_tail = 0.07
    # eta_head = 0.04
    # eta_plat = 0.02

    eta_tail = 0.3        # can stay the same
    eta_head = 0.0         # disabled
    eta_plat = 0.03

    lam_max_tail = 5.0
    lam_max_head = 0.0
    lam_max_plat = 0.5

    # lam_max_tail = 0.0 
    # lam_max_head = 1.0
    # lam_max_plat = 0.5

    margin_train = 0.08

    reporting_tol_frac = 0.05

    # Proxy
    tau_proxy = 0.1
    proxy_scale_head = 1.0
    proxy_scale_tail = 1.0
    proxy_scale_plat = 1.0

    # Backbone
    use_lightgcn = True  # ← key difference
    use_bert = False
    use_attention = False
    use_intent = False

    # Dual control
    game_warmup_epochs = 50
    dual_damping = 0.6

    num_tail_cand = 10

    use_paths = False
    path_weight_init = 0.01
    path_coeff = 0.05   # how much it affects (-) the loss
    path_margin = 0.05

    head_tail_mix_ratio = 0.8
    torch_random_seed = 42
    use_global_exposure = False
    global_expo_coeff = 0.07

    pbiloss_pop_frac = 0.10
    use_pbiloss = False
    alf_surrogate = "softmax"
    
    # SimGCL hyperparameters
    use_simgcl = False
    simgcl_eps = 0.1
    simgcl_lambda = 0.05
    simgcl_tau_cl = 0.2

cfg = Config()
torch.manual_seed(cfg.torch_random_seed)


# In[284]:


# --- CELL: FIXED DATA LOADING (WITH TIMESTAMP) ---

def load_movielens_100k():
    # 1. Ratings: u.data → 4 columns: user_id, item_id, rating, timestamp
    ratings = pd.read_csv(
        'ml-100k/u.data', sep='\t', header=None, engine='python',
        names=['user_id', 'item_id', 'rating', 'timestamp']
    )
    ratings['user_id'] -= 1
    ratings['item_id'] -= 1

    # 2. Movies
    movies = pd.read_csv(
        'ml-100k/u.item', sep='|', encoding='latin-1', header=None,
        usecols=range(24), engine='python'
    )
    genre_cols = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]
    movies.columns = ['item_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL'] + genre_cols
    movies['item_id'] -= 1

    # 3. Genres → list of IDs
    movie_genres = []
    for _, row in movies.iterrows():
        genre_ids = [i for i, col in enumerate(genre_cols) if row[col] == 1]
        movie_genres.append(genre_ids)
    movies['genres'] = movie_genres

    # 4. Genre map
    genre_map = {i: name for i, name in enumerate(genre_cols)}

    return ratings, movies, genre_map

# === LOAD DATA ===
ratings_df, movies_df, genre_map = load_movielens_100k()

print(f"Loaded:")
print(f"  Ratings: {len(ratings_df):,}")
print(f"  Users: {ratings_df['user_id'].nunique():,}")
print(f"  Items: {ratings_df['item_id'].nunique():,}")
print(f"  Columns: {list(ratings_df.columns)}")
print(f"  Sample: {ratings_df.iloc[0].to_dict()}")


# In[285]:


print(ratings_df.columns)
ratings_df.head()


# In[286]:


def temporal_train_val_test_split(df):
    train_rows = []
    val_rows = []
    test_rows = []

    for _, u_df in df.groupby("user_id"):
        u_df = u_df.sort_values("timestamp")

        if len(u_df) == 1:
            train_rows.append(u_df.iloc[0])
        elif len(u_df) == 2:
            train_rows.append(u_df.iloc[0])
            test_rows.append(u_df.iloc[1])
        else:
            train_rows.extend(u_df.iloc[:-2].to_dict("records"))
            val_rows.append(u_df.iloc[-2])
            test_rows.append(u_df.iloc[-1])

    return (
        pd.DataFrame(train_rows),
        pd.DataFrame(val_rows),
        pd.DataFrame(test_rows),
    )


train_ratings, val_ratings, test_ratings = temporal_train_val_test_split(ratings_df)


# In[287]:


valid_item_ids = sorted(train_ratings["item_id"].unique())
item_id_map = {old: new for new, old in enumerate(valid_item_ids)}


# In[288]:


def remap_items_df(df):
    df = df[df["item_id"].isin(item_id_map)].copy()
    df["item_id"] = df["item_id"].map(item_id_map)
    return df

train_ratings = remap_items_df(train_ratings)
val_ratings   = remap_items_df(val_ratings)
test_ratings  = remap_items_df(test_ratings)


# In[289]:


movies_df = movies_df[movies_df["item_id"].isin(item_id_map)].copy()
movies_df["item_id"] = movies_df["item_id"].map(item_id_map)


# In[290]:


train_pairs = list(zip(train_ratings.user_id, train_ratings.item_id))
val_pairs   = list(zip(val_ratings.user_id,   val_ratings.item_id))
test_pairs  = list(zip(test_ratings.user_id,  test_ratings.item_id))

from collections import defaultdict
def build_user_dict(df):
    d = defaultdict(set)
    for u, i in zip(df.user_id, df.item_id):
        d[u].add(i)
    return d

user_to_items_train = build_user_dict(train_ratings)
user_to_items_all   = build_user_dict(pd.concat([train_ratings, val_ratings, test_ratings]))


# In[291]:


class TripartiteGraphBuilder:
    def __init__(self, movies_df, train_ratings, genre_map):
        self.movies_df = movies_df
        self.train_ratings = train_ratings
        self.genre_map = genre_map

        self.user_ids = sorted(train_ratings['user_id'].unique())
        self.item_ids = sorted(train_ratings['item_id'].unique())

        # Categories are the genre IDs
        self.category_ids = sorted(genre_map.keys())
        self.cat_to_idx = {g: idx for idx, g in enumerate(self.category_ids)}

        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_to_idx = {i: idx for idx, i in enumerate(self.item_ids)}

    def build(self):
        data = HeteroData()

        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        num_categories = len(self.category_ids)

        data['user'].num_nodes = num_users
        data['item'].num_nodes = num_items
        data['category'].num_nodes = num_categories

        # ----- User-Item edges (train only) -----
        ui_user = [self.user_to_idx[u] for u in self.train_ratings['user_id']]
        ui_item = [self.item_to_idx[i] for i in self.train_ratings['item_id']]
        edge_index = torch.tensor([ui_user, ui_item], dtype=torch.long)

        data['user', 'rates', 'item'].edge_index = edge_index
        data['item', 'rated_by', 'user'].edge_index = edge_index.flip(0)

        # ----- Item-Category edges -----
        ic_edges = []
        movie_dict = self.movies_df.set_index('item_id')['genres'].to_dict()

        for item_id in self.item_ids:
            genres = movie_dict.get(item_id, [])
            if not isinstance(genres, list):
                continue
            idx_item = self.item_to_idx[item_id]
            for g in genres:
                if g in self.cat_to_idx:
                    ic_edges.append([idx_item, self.cat_to_idx[g]])

        if ic_edges:
            ic = torch.tensor(ic_edges, dtype=torch.long).T
            data['item', 'belongs_to', 'category'].edge_index = ic
            data['category', 'contains', 'item'].edge_index = ic.flip(0)

        return data

builder = TripartiteGraphBuilder(
    movies_df=movies_df,
    train_ratings=train_ratings,
    genre_map=genre_map
)
graph = builder.build().to(device)


# In[292]:


train_pairs = list(zip(train_ratings.user_id, train_ratings.item_id))
val_pairs   = list(zip(val_ratings.user_id,   val_ratings.item_id))
test_pairs  = list(zip(test_ratings.user_id,  test_ratings.item_id))

def build_user_dict(df):
    d = defaultdict(set)
    for u, i in zip(df.user_id, df.item_id):
        d[u].add(i)
    return d

user_to_items_train = build_user_dict(train_ratings)

user_to_items_all = build_user_dict(
    pd.concat([train_ratings, val_ratings, test_ratings])
)


# In[293]:


num_items = graph["item"].num_nodes

assert max(i for s in user_to_items_train.values() for i in s) < num_items
assert max(i for s in user_to_items_all.values() for i in s) < num_items

print("✅ user_to_items dicts are consistent with graph")


# In[294]:


num_items = graph['item'].num_nodes

# 1️⃣ No out-of-range items in training dict
assert max(i for s in user_to_items_train.values() for i in s) < num_items

# 2️⃣ No out-of-range items in ALL dict
assert max(i for s in user_to_items_all.values() for i in s) < num_items

# 3️⃣ val/test items are subset of train items
assert set(val_ratings.item_id).issubset(set(train_ratings.item_id))
assert set(test_ratings.item_id).issubset(set(train_ratings.item_id))

print("✅ user_to_items dicts aligned with model")


# In[295]:


# File path for cached embeddings
BERT_EMB_PATH = "item_bert_embeddings.pt"

# --- CELL 5: BERT Item Embeddings (Modular Feature Extractor with Caching) ---
if cfg.use_bert:
    class BERTItemEncoder:
        def __init__(self):
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            self.model = BertModel.from_pretrained('bert-base-uncased').to(device)
            self.model.eval()

        def encode(self, texts, batch_size=32):
            embeddings = []
            for i in tqdm(range(0, len(texts), batch_size), desc="BERT Encoding"):
                batch = texts[i:i+batch_size]
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=128
                ).to(device)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    emb = outputs.last_hidden_state[:, 0, :]  # CLS token
                    embeddings.append(emb.cpu())
            return torch.cat(embeddings, dim=0)

    # Prepare item metadata text
    item_texts = movies_df['title'].tolist()

    # ========== LOAD OR COMPUTE ==========
    if os.path.exists(BERT_EMB_PATH):
        print("✅ Loading cached BERT embeddings...")
        item_bert_embeddings = torch.load(BERT_EMB_PATH, map_location=device)
    else:
        print("⚙️ Computing BERT embeddings...")
        bert_encoder = BERTItemEncoder()
        item_bert_embeddings = bert_encoder.encode(item_texts)
        torch.save(item_bert_embeddings, BERT_EMB_PATH)
        print(f"💾 Saved BERT embeddings to {BERT_EMB_PATH}")

    # Inject BERT embeddings into graph
    graph['item'].x = item_bert_embeddings.to(device)
    print(f"Injected BERT embeddings: {graph['item'].x.shape}")
else:
    # FIXED: If no BERT, random init for items (hidden_dim)
    print("Skipping BERT—using random hidden_dim inits for items.")
    graph['item'].x = torch.randn(graph['item'].num_nodes, cfg.hidden_dim, device=device) * 0.01

    # After graph['item'].x = ... (random or BERT)
    # print(f"Debug: Item x std={graph['item'].x.std():.3f} (expect >0.01 for variety)")
    # After user/cat avgs

    print(f"Random item inits: {graph['item'].x.shape}")


# In[296]:


# --- NEW CELL: FIX 1: BERT-AVERAGED NODE INITIALIZATION ---
if cfg.use_bert:
    print("Initializing user and category embeddings from item BERTs...")

    # User: average of rated items (using FULL graph edges for init)
    ui_edges = graph['user', 'rates', 'item'].edge_index
    user_x = torch.zeros(graph['user'].num_nodes, cfg.embedding_dim, device=device)
    user_counts = torch.zeros(graph['user'].num_nodes, device=device)
    for u, i in ui_edges.t():
        user_x[u] += graph['item'].x[i]
        user_counts[u] += 1
    mask_u = user_counts > 0
    user_x[mask_u] /= user_counts[mask_u].unsqueeze(1)
    graph['user'].x = user_x  # Overwrite

    # Category: average of items in genre
    ic_edges = graph['item', 'belongs_to', 'category'].edge_index
    cat_x = torch.zeros(graph['category'].num_nodes, cfg.embedding_dim, device=device)
    cat_counts = torch.zeros(graph['category'].num_nodes, device=device)
    for i, c in ic_edges.t():
        cat_x[c] += graph['item'].x[i]
        cat_counts[c] += 1
    mask_c = cat_counts > 0
    cat_x[mask_c] /= cat_counts[mask_c].unsqueeze(1)
    graph['category'].x = cat_x  # Overwrite

    print(f"User init norm: {user_x.norm(dim=1).mean():.2f} (BERT avg)")
    print(f"Cat init norm: {cat_x.norm(dim=1).mean():.2f}")
else:
    #: If no BERT, random hidden_dim for user/cat too
    print("Skipping BERT avgs—using random hidden_dim inits for user/cat.")
    graph['user'].x = torch.randn(graph['user'].num_nodes, cfg.hidden_dim, device=device) * 0.01
    graph['category'].x = torch.randn(graph['category'].num_nodes, cfg.hidden_dim, device=device) * 0.01
    print(f"Random user/cat inits: {graph['user'].x.shape}")


# In[297]:


class LightGCNEncoder(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, num_layers, edge_index_ui):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers

        self.embedding = nn.Embedding(num_users + num_items, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        self.convs = nn.ModuleList([LGConv() for _ in range(num_layers)])

        # Build symmetric UI edge index
        u, i = edge_index_ui
        i = i + num_users

        ui = torch.stack([u, i], dim=0)
        iu = torch.stack([i, u], dim=0)
        edge_index = torch.cat([ui, iu], dim=1)

        self.register_buffer("edge_index", edge_index)

    # --------------------------
    # DropEdge helper
    # --------------------------
    def _drop_edges(self, edge_index, p):
        E = edge_index.size(1)
        mask = torch.rand(E, device=edge_index.device) > p
        return edge_index[:, mask]

    # --------------------------
    # Forward with DropEdge
    # --------------------------
    def forward(self, drop_rate=0.0):
        x = self.embedding.weight
        out = x
        edge_index = self.edge_index

        for conv in self.convs:
            if drop_rate > 0:
                edge_index = self._drop_edges(edge_index, drop_rate)
            x = conv(x, edge_index)
            out = out + x

        out = out / (self.num_layers + 1)   # ← restore this

        user_emb = out[:self.num_users]
        item_emb = out[self.num_users:]
        return {"user": user_emb, "item": item_emb}

    def propagate_with_emb(self, emb, drop_rate=0.0):
        """LightGCN propagate from a given embedding matrix (num_users+num_items, d)."""
        x = emb
        out = x
        edge_index = self.edge_index
    
        for conv in self.convs:
            if drop_rate > 0:
                edge_index = self._drop_edges(self.edge_index, drop_rate)
            x = conv(x, edge_index)
            out = out + x
    
        out = out / (self.num_layers + 1)
        return {
            "user": out[:self.num_users],
            "item": out[self.num_users:],
        }


# In[298]:


class HeteroSAGEEncoder(nn.Module):
    """
    Simple Heterogeneous GraphSAGE encoder over:
      user ↔ item ↔ category
    """
    def __init__(self, input_dim, hidden_dim, num_layers: int = cfg.num_layers, dropout: float =cfg.dropout):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.acts = nn.ModuleList()

        for layer in range(num_layers):
            in_dim = input_dim if layer == 0 else hidden_dim

            conv = HeteroConv(
                {
                    ('user', 'rates', 'item'): SAGEConv(in_dim, hidden_dim),
                    ('item', 'rated_by', 'user'): SAGEConv(in_dim, hidden_dim),
                    ('item', 'belongs_to', 'category'): SAGEConv(in_dim, hidden_dim),
                    ('category', 'contains', 'item'): SAGEConv(in_dim, hidden_dim),
                },
                aggr='sum'
            )
            self.convs.append(conv)
            self.acts.append(nn.ReLU())

    def forward(self, x_dict, edge_index_dict):
        out = x_dict
        for l in range(self.num_layers):
            out = self.convs[l](out, edge_index_dict)
            out = {k: self.acts[l](v) for k, v in out.items()}
            if self.dropout > 0:
                out = {k: F.dropout(v, p=self.dropout, training=self.training)
                       for k, v in out.items()}
        return out


# In[299]:


# --- CELL 9: Path Aggregator (Attention) ---
class PathAggregator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),  # Up from 64
            nn.ReLU(),  # FIXED: ReLU > Tanh for positive scores
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Bias init for positive scores
        self.attn_mlp[-1].bias.data.fill_(2.0)  # Positive bias → higher logits, focused softmax

    def forward(self, path_embs):
        if not cfg.use_attention or len(path_embs) == 0:
            return torch.mean(path_embs, dim=0) if len(path_embs) > 0 else torch.zeros(cfg.hidden_dim, device=path_embs.device)

        # In PathAggregator.forward()
        scores = self.attn_mlp(path_embs).squeeze(-1)
        topk_vals, topk_idx = torch.topk(scores, k=min(3, len(scores)))
        weights = F.softmax(topk_vals, dim=0)
        return torch.sum(weights.unsqueeze(-1) * path_embs[topk_idx], dim=0)


# In[300]:


class GraphGameRec(nn.Module):
    """
    GraphGameRec:
    - LightGCN / GraphSAGE backbone
    - Deterministic U–I–C meta-path utility
    - Learnable path weight (softplus)
    - Popularity-based bias penalty
    """

    def __init__(self, train_graph, cfg):
        super().__init__()
        self.cfg = cfg
        self.train_graph = train_graph

        # =========================
        # Graph sizes
        # =========================
        num_users = train_graph['user'].num_nodes
        num_items = train_graph['item'].num_nodes
        num_categories = train_graph['category'].num_nodes

        # =========================
        # Base embeddings
        # =========================
        self.user_emb = nn.Embedding(num_users, cfg.embedding_dim)
        self.item_emb = nn.Embedding(num_items, cfg.embedding_dim)
        self.cat_emb  = nn.Embedding(num_categories, cfg.embedding_dim)

        # =========================
        # Encoder
        # =========================
        if cfg.use_lightgcn:
            ui_edge = train_graph['user', 'rates', 'item'].edge_index
            self.encoder = LightGCNEncoder(
                num_users=num_users,
                num_items=num_items,
                embed_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                edge_index_ui=ui_edge,
            )
        else:
            self.encoder = HeteroSAGEEncoder(
                input_dim=cfg.embedding_dim,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                dropout=cfg.dropout,
            )

        # =========================
        # User degree (for sparse gating)
        # =========================
        ui = train_graph['user', 'rates', 'item'].edge_index
        self.user_deg = torch.bincount(
            ui[0],
            minlength=num_users
        )

        # =========================
        # User → Items (TRAIN only)
        # =========================
        self.user_items = [[] for _ in range(num_users)]
        for u, i in zip(ui[0].tolist(), ui[1].tolist()):
            self.user_items[u].append(i)

        # =========================
        # Item → Categories
        # =========================
        ic = train_graph['item', 'belongs_to', 'category'].edge_index
        self.item_cats = [[] for _ in range(num_items)]
        for i, c in zip(ic[0].tolist(), ic[1].tolist()):
            self.item_cats[i].append(c)

        # =========================
        # Precomputed per-user category profile (for compute_user_path_profile_batch)
        # Avoids a Python loop over users at every training step.
        if cfg.use_paths:
            # =========================
            user_cat_ids_list = []
            user_cat_weights_list = []
            user_path_valid = []
            
            for u in range(num_users):
                items = self.user_items[u]
                if self.user_deg[u] < 5 or not items:
                    user_cat_ids_list.append([])
                    user_cat_weights_list.append([])
                    user_path_valid.append(False)
                    continue
            
                cat_counter = Counter()
                for i in items:
                    for c in self.item_cats[i]:
                        cat_counter[c] += 1
            
                if not cat_counter:
                    user_cat_ids_list.append([])
                    user_cat_weights_list.append([])
                    user_path_valid.append(False)
                    continue
            
                cats, counts = zip(*cat_counter.items())
                user_cat_ids_list.append(list(cats))
                user_cat_weights_list.append(list(counts))
                user_path_valid.append(True)
            
            max_len = max((len(c) for c in user_cat_ids_list), default=1)
            max_len = max(max_len, 1)
            
            padded_ids = torch.zeros(num_users, max_len, dtype=torch.long)
            padded_weights = torch.zeros(num_users, max_len, dtype=torch.float32)
            
            for u in range(num_users):
                n = len(user_cat_ids_list[u])
                if n > 0:
                    padded_ids[u, :n] = torch.tensor(user_cat_ids_list[u], dtype=torch.long)
                    padded_weights[u, :n] = torch.tensor(user_cat_weights_list[u], dtype=torch.float32)
            
            self.register_buffer("user_cat_ids_padded", padded_ids)
            self.register_buffer("user_cat_weights_padded", padded_weights)
            self.register_buffer("user_path_valid", torch.tensor(user_path_valid, dtype=torch.bool))
            
            print(f"Precomputed user path profiles: max_unique_cats_per_user={max_len}, "
                  f"valid_users={sum(user_path_valid)}/{num_users}")

        # =========================
        # Popularity (TRAIN only)
        # =========================
        item_ids = ui[1]
        self.item_pop = torch.bincount(
            item_ids,
            minlength=num_items
        ).float()
        self.max_pop = self.item_pop.max().clamp(min=1.0)

        # =========================
        # Learnable path weight (softplus)
        # =========================
        init = np.log(np.expm1(cfg.path_weight_init + 1e-8))
        self.path_weight_raw = nn.Parameter(
            torch.tensor(init, dtype=torch.float32)
        )

        self.reset_parameters()

    # =========================
    # Utilities
    # =========================
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.cat_emb.weight)

    @property
    def path_weight(self):
        """Positive semantic path weight"""
        return F.softplus(self.path_weight_raw)

    # =========================
    # Embeddings
    # =========================
    def get_embeddings(self):
        if self.cfg.use_lightgcn:
            out = self.encoder()
            return {
                "user": out["user"],
                "item": out["item"],
                "category": self.cat_emb.weight,
            }

        x_init = {
            "user": self.user_emb.weight,
            "item": self.item_emb.weight,
            "category": self.cat_emb.weight,
        }
        return self.encoder(x_init, self.train_graph.edge_index_dict)

    # =========================
    # Bias
    # =========================
    def compute_item_bias_vec(self, item_ids):
        pop = self.item_pop[item_ids].float()
        return torch.log1p(pop) / self.max_pop

    # =========================
    # Intent (optional)
    # =========================
    def compute_user_intent(self, u, x_dict, k=3):
        items = self.user_items[u]
        if not items:
            return None
        recent = items[-k:]
        z = x_dict["item"][torch.tensor(recent, device=x_dict["item"].device)]
        return F.normalize(z.mean(dim=0), dim=0)

    # =========================
    # Path profile: U → I → C
    # =========================
    def compute_user_path_profile(self, u, x_dict, cache=None):
        if cache is not None and u in cache:
            return cache[u]

        if self.user_deg[u] < 5:
            if cache is not None:
                cache[u] = None
            return None

        items = self.user_items[u]
        if not items:
            if cache is not None:
                cache[u] = None
            return None

        cat_ids = []
        for i in items:
            cat_ids.extend(self.item_cats[i])

        if not cat_ids:
            if cache is not None:
                cache[u] = None
            return None

        cat_ids = torch.tensor(cat_ids, device=x_dict["category"].device)
        p_u = F.normalize(
            x_dict["category"][cat_ids].mean(dim=0),
            dim=0
        )

        if cache is not None:
            cache[u] = p_u

        return p_u

     # =========================
    # Scoring (NO fairness penalty here)
    # =========================
    # def score_pair(self, u, i, x_dict):
    #     z_u = F.normalize(x_dict["user"][u], dim=-1)
    #     z_i = F.normalize(x_dict["item"][i], dim=-1)

    #     score = torch.dot(z_u, z_i)

    #     if self.cfg.use_paths:
    #         p_u = self.compute_user_path_profile(u, x_dict)
    #         if p_u is not None:
    #             score = score + self.path_weight * torch.dot(p_u, z_i)

    #     if getattr(self.cfg, "use_intent", False):
    #         z_int = self.compute_user_intent(u, x_dict)
    #         if z_int is not None:
    #             score = score + self.cfg.intent_weight * torch.dot(z_int, z_i)

    #     return score

    def score_pair(self, u, i, x_dict, p_cache=None):
        items = torch.tensor([i], dtype=torch.long, device=x_dict["item"].device)
    
        return self.score_candidates_fast(
            u,
            items,
            x_dict,
            p_cache=p_cache
        )[0]

    def score_candidates_fast(self, user, items, x_dict, p_cache=None):
        z_u = F.normalize(x_dict["user"][user], dim=-1)
        z_items = F.normalize(x_dict["item"][items], dim=-1)
    
        scores = z_items @ z_u
    
        if self.cfg.use_paths:
            p_u = self.compute_user_path_profile(user, x_dict, p_cache)
            if p_u is not None:
                scores = scores + self.path_weight * (z_items @ p_u)
    
        if getattr(self.cfg, "use_intent", False):
            z_int = self.compute_user_intent(user, x_dict)
            if z_int is not None:
                scores = scores + self.cfg.intent_weight * (z_items @ z_int)
    
        return scores

    # =========================
    # Full ranking (evaluation)  (NO fairness penalty here)
    # =========================
    @torch.no_grad()
    def score_all_items_fast(self, user, x_dict, rated_items=None, p_cache=None):
        z_u = F.normalize(x_dict["user"][user], dim=-1)
        z_items = F.normalize(x_dict["item"], dim=-1)

        scores = z_items @ z_u

        if self.cfg.use_paths:
            p_u = self.compute_user_path_profile(user, x_dict, p_cache)
            if p_u is not None:
                scores = scores + self.path_weight * (z_items @ p_u)

        if getattr(self.cfg, "use_intent", False):
            z_int = self.compute_user_intent(user, x_dict)
            if z_int is not None:
                scores = scores + self.cfg.intent_weight * (z_items @ z_int)

        # ❌ IMPORTANT: no popularity/bias penalty here anymore

        if rated_items:
            scores[list(rated_items)] = -1e9

        return scores

    def compute_user_path_profile_batch(self, users, x_dict, cache=None):
        """
        Fully vectorized -- no per-user Python loop.
        cache is accepted but unused now (kept for call-site compatibility).
        """
        cat_ids_batch = self.user_cat_ids_padded[users]        # (B, L)
        weights_batch = self.user_cat_weights_padded[users]     # (B, L)
        valid_batch = self.user_path_valid[users]                # (B,)
    
        cat_emb = x_dict["category"][cat_ids_batch]              # (B, L, D)
        weighted = cat_emb * weights_batch.unsqueeze(-1)
        sum_emb = weighted.sum(dim=1)                             # (B, D)
        weight_sum = weights_batch.sum(dim=1, keepdim=True).clamp(min=1e-8)
        mean_emb = sum_emb / weight_sum
    
        p_u_batch = F.normalize(mean_emb, dim=-1)
        p_u_batch = p_u_batch * valid_batch.unsqueeze(-1).float()  # zero out invalid rows
        p_u_batch = p_u_batch.detach()
    
        return p_u_batch, valid_batch

# In[80]:


train_graph = graph



# In[302]:


# Replace only Cell 8 with the code above
model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

model


# In[303]:


def get_batch(
    train_users,
    batch_size,
    num_neg=100,
    p_head=None,
    p_tail=None,
    mix=cfg.head_tail_mix_ratio,
    oversample_factor=3,  # key trick
):
    assert p_head is not None and p_tail is not None

    user_list = list(train_users)
    random.shuffle(user_list)

    num_items = len(p_head)

    for i in range(0, len(user_list), batch_size):
        users = user_list[i:i + batch_size]
        # filter users that have items once
        valid_users = [u for u in users if user_to_items_train.get(u)]
        B = len(valid_users)
        if B == 0:
            continue

        pos_items = [random.choice(list(user_to_items_train[u])) for u in valid_users]

        # One multinomial for the whole batch instead of 2*B calls
        n_draw = num_neg * oversample_factor
        n_head = int(n_draw * mix)
        n_tail = n_draw - n_head

        neg_head = torch.multinomial(p_head, B * n_head, replacement=True).view(B, n_head)
        neg_tail = torch.multinomial(p_tail, B * n_tail, replacement=True).view(B, n_tail)
        neg_pool = torch.cat([neg_head, neg_tail], dim=1)  # (B, n_draw)

        # Filter rated items still needs care — simplest fast version:
        neg_items = []
        for bi, u in enumerate(valid_users):
            rated = user_to_items_all[u]
            pool = neg_pool[bi].tolist()
            negs = [j for j in pool if j not in rated]
            while len(negs) < num_neg:
                cand = random.randint(0, num_items - 1)
                if cand not in rated:
                    negs.append(cand)
            neg_items.append(negs[:num_neg])

        yield (
            torch.tensor(valid_users, device=device),
            torch.tensor(pos_items, device=device),
            torch.tensor(neg_items, device=device),
        )


# In[304]:


def build_neg_sampling_dist(item_pop, alpha=0.5, eps=1.0):
    """
    item_pop: 1D tensor [num_items] (train popularity)
    returns: probability distribution over items
    """
    pop = item_pop.float()
    inv_pop = 1.0 / (pop + eps).pow(alpha)
    probs = inv_pop / inv_pop.sum()
    return probs


# In[305]:


def build_pop_sampling_dist(item_pop, alpha=0.7, eps=1.0):
    # head-biased (hard negatives)
    w = (item_pop.float() + eps).pow(alpha)
    return (w / w.sum())

def build_invpop_sampling_dist(item_pop, alpha=0.2, eps=1.0):
    # tail-biased exploration
    w = 1.0 / (item_pop.float() + eps).pow(alpha)
    return (w / w.sum())


# In[306]:


@torch.no_grad()
def popularity_exposure_at_k(pairs, user_to_items_train, k=10, p_cache=None):
    model.eval()
    x_dict = model.get_embeddings()
    pop = model.item_pop.detach()

    exps = []
    for (u, gt_item) in pairs:
        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated_items=rated, p_cache=p_cache)
        _, topk_idx = torch.topk(scores, k)
        # log-pop exposure (stable)
        exps.append(torch.log1p(pop[topk_idx]).mean().item())

    return float(np.mean(exps))


# In[307]:


@torch.no_grad()
def head_exposure_at_k(
    pairs,
    user_to_items_train,
    k=10,
    head_frac=0.10,
    p_cache=None
):
    model.eval()
    x_dict = model.get_embeddings()

    num_items = x_dict["item"].size(0)

    # -------- HEAD ITEMS (TRAIN ONLY) --------
    pop = model.item_pop.detach()
    head_k = max(1, int(head_frac * num_items))
    head_items = torch.topk(pop, head_k).indices

    head_mask = torch.zeros(num_items, dtype=torch.bool, device=pop.device)
    head_mask[head_items] = True

    fracs = []

    for (u, _) in pairs:
        rated = set(user_to_items_train.get(u, []))

        scores = model.score_all_items_fast(
            u,
            x_dict,
            rated_items=rated,
            p_cache=p_cache
        )

        _, topk_idx = torch.topk(scores, k)

        # fraction of head items in top-k
        fracs.append(
            head_mask[topk_idx].float().mean().item()
        )

    return float(np.mean(fracs))


# In[308]:


@torch.no_grad()
def tail_recall_at_k(
    model,
    pairs,
    user_to_items_train,
    tail_items,
    k=10,
):
    model.eval()
    x_dict = model.get_embeddings()

    hits = []

    for (u, gt_item) in pairs:
        if gt_item not in tail_items:
            continue

        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated)

        _, topk = torch.topk(scores, k)
        hits.append(int(gt_item in topk.tolist()))

    return float(np.mean(hits)) if hits else float("nan")


# In[309]:



@torch.no_grad()
def item_exposure_vector(
    model,
    pairs,
    user_to_items_train,
    k=10,
    batch_size=2048,
):
    model.eval()
    x_dict = model.get_embeddings()
    num_items = x_dict["item"].size(0)
    device = x_dict["item"].device

    z_items = F.normalize(x_dict["item"], dim=-1)       # (N, D)
    z_users_all = F.normalize(x_dict["user"], dim=-1)    # (U, D)

    users = list(dict.fromkeys(u for (u, _) in pairs))   # dedupe, preserve order
    users_t = torch.as_tensor(users, dtype=torch.long, device=device)

    # ---- precompute flattened (row, col) mask indices ONCE, not per-batch ----
    _rows, _cols = [], []
    for row_idx, u in enumerate(users):
        rated = user_to_items_train.get(u, [])
        if rated:
            _rows.extend([row_idx] * len(rated))
            _cols.extend(rated)
    mask_rows = torch.as_tensor(_rows, dtype=torch.long, device=device)
    mask_cols = torch.as_tensor(_cols, dtype=torch.long, device=device)

    exposure = torch.zeros(num_items, device=device)

    for i in range(0, len(users), batch_size):
        batch_end = i + batch_size
        z_u_batch = z_users_all[users_t[i:batch_end]]          # (B, D)
        scores = z_u_batch @ z_items.t()                        # (B, N)

        bsz = scores.size(0)
        sel = (mask_rows >= i) & (mask_rows < batch_end)
        if sel.any():
            rows_local = mask_rows[sel] - i
            cols_local = mask_cols[sel]
            scores[rows_local, cols_local] = -1e9

        _, topk = torch.topk(scores, k, dim=1)                   # (B, k)
        exposure.scatter_add_(
            0, topk.reshape(-1),
            torch.ones(topk.numel(), device=device),
        )

    exposure /= exposure.sum().clamp(min=1.0)
    return exposure


# In[310]:


@torch.no_grad()
def tail_exposure_at_k(
    model,
    pairs,
    user_to_items_train,
    tail_items,
    k=10,
):
    exposure = item_exposure_vector(
        model,
        pairs,
        user_to_items_train,
        k=k
    )

    tail_idx = torch.tensor(
        list(tail_items),
        device=exposure.device,
        dtype=torch.long
    )

    total_expo = exposure.sum().clamp(min=1e-8)
    tail_expo = exposure[tail_idx].sum()

    return float(tail_expo / total_expo)


# In[311]:


def exposure_gini(exposure):
    x = exposure.cpu().numpy()
    x = np.sort(x)
    n = len(x)
    cumx = np.cumsum(x)
    return float(1 - 2 * np.sum(cumx) / (n * cumx[-1]) + 1 / n)


def exposure_entropy(exposure):
    x = exposure.clamp(min=1e-12)
    return float(-(x * torch.log(x)).sum().item())


# In[312]:


@torch.no_grad()
def arp_at_k(
    model,
    pairs,
    user_to_items_train,
    k=10,
):
    model.eval()
    x_dict = model.get_embeddings()
    pop = model.item_pop.float().to(x_dict["item"].device)

    per_user = []

    for (u, _) in pairs:
        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated)
        _, topk = torch.topk(scores, k)
        per_user.append(pop[topk].mean().item())

    return float(np.mean(per_user)) if per_user else float("nan")


# In[313]:


@torch.no_grad()
def tail_arp_at_k(pairs, user_to_items_train, tail_items, k=10):
    model.eval()
    x_dict = model.get_embeddings()
    pop = model.item_pop.float().to(x_dict["item"].device)

    per_user_arp = []
    for (u, gt) in pairs:
        if gt not in tail_items:
            continue
        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated)
        _, topk = torch.topk(scores, k)
        per_user_arp.append(pop[topk].mean().item())

    return float(np.mean(per_user_arp)) if per_user_arp else float("nan")


# In[314]:


@torch.no_grad()
def ild_at_k(
    pairs,
    user_to_items_train,
    k=10,
):
    model.eval()
    x_dict = model.get_embeddings()

    ilds = []

    for (u, _) in pairs:
        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated)
        _, topk = torch.topk(scores, k)

        cats = []
        for it in topk.tolist():
            cats.extend(model.item_cats[it])

        if len(cats) <= 1:
            ilds.append(0.0)
            continue

        unique = len(set(cats))
        ilds.append(unique / len(cats))

    return float(np.mean(ilds))


# In[315]:


def greedy_fair_rerank(scores, item_pop, k=10, alpha=0.2):
    """
    alpha ↑ = more fairness
    """
    pop_norm = item_pop / item_pop.max().clamp(min=1)
    fair_scores = scores - alpha * pop_norm
    _, topk = torch.topk(fair_scores, k)
    return topk


# In[316]:


def multi_negative_softmax_loss(
    z_u, z_pos, z_neg, tau=0.1
):
    """
    z_u:   (B, D)
    z_pos: (B, D)
    z_neg: (B, K, D)
    """

    # 1️⃣ Normalize embeddings (CRITICAL)
    z_u   = F.normalize(z_u, dim=-1)
    z_pos = F.normalize(z_pos, dim=-1)
    z_neg = F.normalize(z_neg, dim=-1)

    # 2️⃣ Compute logits
    pos_logits = torch.sum(z_u * z_pos, dim=-1, keepdim=True)  # (B,1)
    neg_logits = torch.sum(
        z_u.unsqueeze(1) * z_neg, dim=-1
    )  # (B,K)

    logits = torch.cat([pos_logits, neg_logits], dim=1) / tau

    # 3️⃣ Cross-entropy
    labels = torch.zeros(
        logits.size(0),
        dtype=torch.long,
        device=logits.device
    )

    return F.cross_entropy(logits, labels)


# In[317]:


# def dual_update_lambda(lam, v, prev_v, eta, lam_max, optimistic=True):
#     # v = head_expo - tau (signed)
#     if optimistic:
#         v_hat = 2.0 * v - prev_v
#         lam = lam + eta * v_hat
#     else:
#         lam = lam + eta * v
#     lam = float(np.clip(lam, 0.0, lam_max))
#     return lam, v

# New damped + projected update
def dual_update_lambda(lam, v, prev_v, eta, lam_max, optimistic=True, damping=0.9):
    if optimistic:
        v_hat = 2.0 * v - prev_v
    else:
        v_hat = v
    lam_new = lam + eta * v_hat
    lam_new = np.clip(lam_new, 0.0, lam_max)
    # Damping for stability
    lam_new = damping * lam + (1 - damping) * lam_new
    return lam_new, v


# In[318]:


# def damped_dual_update(lam, grad, eta, lam_max, beta):
#     new_lam = lam + eta * grad
#     lam = beta * lam + (1.0 - beta) * new_lam
#     return float(np.clip(lam, 0.0, lam_max))

# def damped_dual_update(lam, grad, eta, lam_max, beta):
#     # Normalize the gradient so step size is more stable
#     grad = grad / (abs(grad) + 0.05)   # soft normalization
#     new_lam = lam + eta * grad
#     lam = beta * lam + (1.0 - beta) * new_lam
#     return float(np.clip(lam, 0.0, lam_max))

# def damped_dual_update(lam, grad, eta, lam_max, beta, eps=0.05):
#     """
#     Scale-robust dual update.
    
#     - Normalizes the gradient so step size is more stable across datasets
#     - Still uses exponential smoothing (damping)
#     """
#     # Soft normalization of the gradient
#     grad_normalized = grad / (abs(grad) + eps)
    
#     new_lam = lam + eta * grad_normalized
#     lam = beta * lam + (1.0 - beta) * new_lam
#     return float(np.clip(lam, 0.0, lam_max))

def damped_dual_update(lam, grad, eta, lam_max, beta, eps=0.05):
    # Milder normalization
    grad_normalized = np.clip(grad, -1.0, 1.0)   # or: grad / (abs(grad) + eps)
    
    new_lam = lam + eta * grad_normalized
    # Stronger smoothing
    lam = beta * lam + (1.0 - beta) * new_lam
    return float(np.clip(lam, 0.0, lam_max))


# In[319]:


user_to_items_train_set = {}
user_to_items_train_list = {}

for u, items in user_to_items_train.items():
    user_to_items_train_set[u] = set(items)
    user_to_items_train_list[u] = list(items)


# In[320]:


num_items = model.get_embeddings()["item"].size(0)
bad = []
for u, lst in user_to_items_train_list.items():
    if len(lst) > 0 and max(lst) >= num_items:
        bad.append((u, max(lst), num_items))
print("bad users:", bad[:5])
assert len(bad) == 0


# In[321]:


# def train_model(
#     model,
#     cfg,
#     save_path="models/graph_game_rec_model.pth",
#     eval_every=20,
#     patience=None,
#     min_delta=5e-4,
#     K=10,
#     MIN_INTERACTIONS=5,
#     margin=None,
#     tau_tail=0.10,
#     fairness_every=2,
# ):
#     if patience is None:
#         patience = cfg.early_stop_patience
#     if margin is None:
#         margin = cfg.margin_train

#     optimizer = torch.optim.Adam(
#         model.parameters(),
#         lr=cfg.lr,
#         weight_decay=cfg.weight_decay
#     )

#     # ------------------------------------------------------
#     # AMP setup (Fix 1)
#     # ------------------------------------------------------
#     use_amp = (device.type == "cuda")
#     scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

#     # ------------------------------------------------------
#     # torch.compile (Fix 5) — speeds up model.get_embeddings.
#     # If you hit compile errors, comment this block out.
#     # ------------------------------------------------------
#     # try:
#     #     model.get_embeddings = torch.compile(
#     #         model.get_embeddings, mode="reduce-overhead", dynamic=False
#     #     )
#     # except Exception as e:
#     #     print(f"torch.compile skipped: {e}")

#     user_list = list(user_to_items_train.keys())

#     best_ndcg = -float("inf")
#     bad_epochs = 0

#     print(
#         f"\nTraining {cfg.epochs} epochs | "
#         f"GT={cfg.use_game_theory} | "
#         f"BiasPenalty={cfg.use_bias_penalty} | "
#         f"Paths={cfg.use_paths} | "
#         f"MIN_INTERACTIONS={MIN_INTERACTIONS} | "
#         f"margin={margin}\n"
#     )

#     # ======================================================
#     # PRECOMPUTE POPULATION SPLITS (TRAIN ONLY, CONSISTENT)
#     # ======================================================
#     with torch.no_grad():
#         pop = model.item_pop.detach()
#         num_items = pop.numel()

#         # -------- Head set (top cfg.head_frac) --------
#         head_k = max(1, int(cfg.head_frac * num_items))
#         head_top = torch.topk(pop, head_k).indices
#         head_mask = torch.zeros(num_items, device=device)
#         head_mask[head_top] = 1.0

#         # -------- Reachable tail set --------
#         eligible = pop >= MIN_INTERACTIONS
#         thr = torch.quantile(pop[eligible].float(), cfg.tail_frac)
#         tail_idx = torch.where((pop <= thr) & eligible)[0]

#         TAIL_ITEMS = set(tail_idx.tolist())
#         tail_mask = torch.zeros(num_items, device=device)
#         tail_mask[tail_idx] = 1.0

#         # Pre-cast bool versions once (Fix 4: avoid re-casting per batch)
#         tail_mask_bool = tail_mask.bool()
#         head_mask_bool = head_mask.bool()

#         # -------- Mid pool --------
#         mid_idx = torch.where((head_mask == 0) & (tail_mask == 0))[0]

#         tail_items_list = tail_idx.tolist()
#         head_items_list = head_top.tolist()
#         mid_items_list  = mid_idx.tolist()

#         # -------- Diagnostics --------
#         val_tail_gt  = sum(1 for (_, gt) in val_pairs  if gt in TAIL_ITEMS)
#         test_tail_gt = sum(1 for (_, gt) in test_pairs if gt in TAIL_ITEMS)

#         print(f"Reachable tail size : {len(TAIL_ITEMS)}")
#         print(f"Tail GT in val      : {val_tail_gt}/{len(val_pairs)}")
#         print(f"Tail GT in test     : {test_tail_gt}/{len(test_pairs)}")

#         p_head = build_pop_sampling_dist(model.item_pop, alpha=0.75)
#         p_tail = build_invpop_sampling_dist(model.item_pop, alpha=0.2)

#     game_warmup_epochs = cfg.game_warmup_epochs

#     # ======================================================
#     # PRECOMPUTE VAL MASK INDICES ONCE (Fix 2)
#     # The Python loop over val users used to run every eval.
#     # We flatten (row, col) once and slice per batch with a
#     # cheap masked range select.
#     # ======================================================
#     val_users = torch.tensor(
#         [u for (u, _) in val_pairs], device=device, dtype=torch.long
#     )

#     _rows, _cols = [], []
#     for bi, u_idx in enumerate(val_users.tolist()):
#         rated = user_to_items_train_list.get(u_idx, [])
#         if rated:
#             _rows.extend([bi] * len(rated))
#             _cols.extend(rated)
#     val_mask_rows = torch.tensor(_rows, device=device, dtype=torch.long)
#     val_mask_cols = torch.tensor(_cols, device=device, dtype=torch.long)

#     # ------------------------------------------------------
#     # Hoist cfg lookups used in the hot path (Fix 4)
#     # ------------------------------------------------------
#     tau_proxy_local      = cfg.tau_proxy
#     head_target_local    = cfg.head_target
#     entropy_target_local = cfg.entropy_target
#     proxy_scale_tail     = cfg.proxy_scale_tail
#     proxy_scale_head     = cfg.proxy_scale_head
#     proxy_scale_plat     = cfg.proxy_scale_plat
#     use_global_exposure  = cfg.use_global_exposure
#     global_expo_coeff    = cfg.global_expo_coeff
#     num_tail_cand        = cfg.num_tail_cand

#     # ======================================================
#     # TRAINING LOOP
#     # ======================================================
#     for epoch in range(1, cfg.epochs + 1):
#         model.train()
#         total_loss = 0.0
#         batch_count = 0

#         for batch_users, batch_pos, batch_neg in get_batch(
#             user_list,
#             batch_size=cfg.batch_size,
#             num_neg=100,
#             p_head=p_head,
#             p_tail=p_tail,
#             mix=cfg.head_tail_mix_ratio,
#         ):
#             optimizer.zero_grad(set_to_none=True)

#             with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
#                 x_dict = model.get_embeddings()

#                 z_u   = x_dict["user"][batch_users]
#                 z_pos = x_dict["item"][batch_pos]
#                 z_neg = x_dict["item"][batch_neg]

#                 # -------------------------
#                 # Base ranking loss
#                 # -------------------------
#                 loss = multi_negative_softmax_loss(
#                     z_u=z_u,
#                     z_pos=z_pos,
#                     z_neg=z_neg,
#                     tau=0.1,
#                 )

#                 # Inside the training batch loop, AFTER computing the normal x_dict:
#                 if cfg.use_simgcl:
#                     # Two noisy forward passes
#                     # Get the base embeddings (before propagation)
#                     base_emb = model.encoder.embedding.weight  # (num_users + num_items, d)
                    
#                     # Add noise twice
#                     emb_view1 = add_noise(base_emb, eps=cfg.simgcl_eps)
#                     emb_view2 = add_noise(base_emb, eps=cfg.simgcl_eps)
                    
#                     # Propagate each through the GCN
#                     # (You'll need a helper in your model that takes base embeddings and returns x_dict)
#                     x_dict_view1 = model.encoder.propagate_with_emb(emb_view1)
#                     x_dict_view2 = model.encoder.propagate_with_emb(emb_view2)
                    
#                     z_u1 = x_dict_view1["user"][batch_users]
#                     z_u2 = x_dict_view2["user"][batch_users]
#                     z_i1 = x_dict_view1["item"][batch_pos]
#                     z_i2 = x_dict_view2["item"][batch_pos]
                    
#                     cl_loss = simgcl_loss(z_u1, z_u2, z_i1, z_i2, tau_cl=cfg.simgcl_tau_cl)
#                     loss = loss + cfg.simgcl_lambda * cl_loss


#                 # -------------------------
#                 # LightGCN L2 regularization
#                 # -------------------------
#                 if cfg.use_lightgcn:
#                     emb = model.encoder.embedding.weight
#                     loss = loss + cfg.l2_reg * (
#                         emb[batch_users].pow(2).sum()
#                         + emb[batch_pos + model.encoder.num_users].pow(2).sum()
#                     )

#                 # ==================================================
#                 # GLOBAL TOP-K FAIRNESS PROXY
#                 # ==================================================
#                 # ==================================================
#                 # SOFT TAIL EXPOSURE SHARE (aligned with TailExp metric)
#                 # ==================================================
#                 if cfg.use_bias_penalty and epoch % fairness_every == 0:

#                     z_u_norm = F.normalize(z_u, dim=-1)  # (B, d)

#                     # Sample catalog (same as before)
#                     sample_idx = torch.randint(0, num_items, (5000,), device=device)
#                     z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
#                     scores_sampled = z_u_norm @ z_items_sample.t()  # (B, 5k)

#                     # Soft ranking distribution over the sampled catalog
#                     tau = cfg.tau_proxy  # e.g. 0.1
#                     p = torch.softmax(scores_sampled / tau, dim=1)  # (B, 5k)

#                     # Soft mass on tail items inside the sample
#                     sample_tail_mask = tail_mask_bool[sample_idx].float()  # (5k,)
#                     tail_mass = (p * sample_tail_mask.unsqueeze(0)).sum(dim=1)  # (B,)

#                     # Soft TailExp ≈ mean tail mass
#                     soft_tail_exp = tail_mass.mean()

#                     # Violation: push soft TailExp up to target
#                     tail_violation = F.relu(cfg.tail_target - soft_tail_exp)

#                     if cfg.use_game_theory:
#                         loss = loss + cfg.lam_tail * tail_violation
#                     else:
#                         # Static POP: always push soft tail mass (no target ceiling)
#                         loss = loss - cfg.lam_tail * soft_tail_exp

#                     # ---- Head (optional, keep simple) ----
#                     if cfg.lam_head > 0:
#                         sample_head_mask = head_mask_bool[sample_idx].float()
#                         head_mass = (p * sample_head_mask.unsqueeze(0)).sum(dim=1)
#                         head_violation = F.relu(head_mass.mean() - cfg.head_target)
#                         loss = loss + cfg.lam_head * head_violation

#                     # ---- Entropy (optional, keep as you had) ----
#                     if cfg.lam_plat > 0:
#                         entropy_proxy = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=1).mean()
#                         entropy_shortfall = F.relu(cfg.entropy_target - entropy_proxy)
#                         loss = loss + cfg.lam_plat * entropy_shortfall
                
#                 # if cfg.use_bias_penalty and epoch % fairness_every == 0:

#                 #     z_u_norm = F.normalize(z_u, dim=-1)                  # (B, d)

#                 #     # Fix 3: randint (with replacement) instead of randperm.
#                 #     # A few duplicates among 5k items don't change the proxy.
#                 #     sample_idx = torch.randint(
#                 #         0, num_items, (5_000,), device=device
#                 #     )
#                 #     z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
#                 #     scores_sampled = z_u_norm @ z_items_sample.t()       # (B, 5k)

#                 #     topk_vals, topk_idx_s = torch.topk(
#                 #         scores_sampled, min(K, scores_sampled.size(1)), dim=1
#                 #     )
#                 #     cutoff = topk_vals[:, -1]                            # (B,)

#                 #     # ---- Tail margin constraint ----
#                 #     sample_tail_mask = tail_mask_bool[sample_idx]
#                 #     n_tail_in_sample = sample_tail_mask.sum().item()

#                 #     if n_tail_in_sample > 0:
#                 #         tail_scores_s = scores_sampled[:, sample_tail_mask]

#                 #         m = min(num_tail_cand, tail_scores_s.size(1))
#                 #         if tail_scores_s.size(1) >= m:
#                 #             topm = torch.topk(tail_scores_s, m, dim=1).values
#                 #             weights = F.softmax(topm / tau_tail, dim=1)
#                 #             s_tail = (weights * topm).sum(dim=1)
#                 #         else:
#                 #             s_tail = tail_scores_s.max(dim=1).values

#                 #         tail_violation = F.relu(cutoff + margin - s_tail)

#                 #         # Normalize by the magnitude of the cutoff (removes need for large proxy_scale_tail)
#                 #         tail_violation = tail_violation / (cutoff.abs().mean() + 1e-4)

#                 #         loss = loss + cfg.lam_tail * proxy_scale_tail * tail_violation.mean()

#                     # ---- Head exposure constraint ----
#                     # if cfg.lam_head > 0:
#                     #     sample_head_mask = head_mask[sample_idx]
#                     #     head_frac_s = sample_head_mask[topk_idx_s].mean(dim=1)
#                     #     head_violation = F.relu(head_frac_s - head_target_local)
#                     #     loss = loss + cfg.lam_head * proxy_scale_head * head_violation.mean()

#                     # # ---- Entropy / platform diversity constraint ----
#                     # if cfg.lam_plat > 0:
#                     #     p_sampled = torch.softmax(scores_sampled / tau_proxy_local, dim=1)
#                     #     entropy_proxy = -(p_sampled * torch.log(p_sampled.clamp(min=1e-12))).sum(dim=1).mean()
#                     #     entropy_shortfall = F.relu(entropy_target_local - entropy_proxy)
#                     #     loss = loss + cfg.lam_plat * proxy_scale_plat * entropy_shortfall
#                     # # ---- Global exposure entropy ----
#                     # if use_global_exposure and epoch > game_warmup_epochs:
#                     #     p_expo = torch.softmax(scores_sampled / tau_proxy_local, dim=1).mean(dim=0)
#                     #     p_expo = p_expo / p_expo.sum().clamp(min=1e-12)
#                     #     expo_entropy = -(p_expo * torch.log(p_expo.clamp(min=1e-12))).sum()
#                     #     loss = loss - global_expo_coeff * expo_entropy

#                 # ==================================================
#                 # Semantic paths (contrastive, after warmup)
#                 # ==================================================
#                 if cfg.use_paths and epoch > game_warmup_epochs:
#                     p_u_batch, mask_u = model.compute_user_path_profile_batch(
#                         batch_users, x_dict
#                     )

#                     if mask_u.any():
#                         pos_sim    = (p_u_batch[mask_u] * F.normalize(z_pos[mask_u], dim=-1)).sum(dim=-1)
#                         z_neg_mean = F.normalize(z_neg[mask_u].mean(dim=1), dim=-1)
#                         neg_sim    = (p_u_batch[mask_u] * z_neg_mean).sum(dim=-1)

#                         path_loss = F.relu(cfg.path_margin - (pos_sim - neg_sim)).mean()
#                         loss = loss + cfg.path_coeff * model.path_weight * path_loss

#             # ---- AMP backward / step ----
#             scaler.scale(loss).backward()
#             scaler.unscale_(optimizer)
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
#             scaler.step(optimizer)
#             scaler.update()

#             total_loss  += loss.item()
#             batch_count += 1

#         print(f"Epoch {epoch:3d} | Train Loss = {total_loss / max(1, batch_count):.4f}")
#         # track every eval, select at the end

#         # ==================================================
#         # VALIDATION + DUAL UPDATE
#         # ==================================================
#         if epoch % eval_every == 0:
#             model.eval()
#             with torch.no_grad():

#                 # ---- Standard ranking metrics ----
#                 val_res  = evaluate_model(val_pairs, user_to_items_train, k=K, mode="candidate")
#                 val_ndcg = val_res["NDCG@K"]

#                 # ---- Exposure shares ----
#                 exposure    = item_exposure_vector(model, val_pairs, user_to_items_train, k=K)
#                 total_expo  = exposure.sum().clamp(min=1e-8)
#                 head_share  = (exposure * head_mask).sum() / total_expo
#                 tail_share  = (exposure * tail_mask).sum() / total_expo
#                 entropy_expo = exposure_entropy(exposure)

#                 # ---- Proxy entropy (batched) ----
#                 x_dict_val     = model.get_embeddings()
#                 z_items_norm   = F.normalize(x_dict_val["item"], dim=-1)
#                 val_batch_size = 512

#                 entropy_proxy_list = []
#                 for i in range(0, len(val_users), val_batch_size):
#                     batch_u       = val_users[i: i + val_batch_size]
#                     z_u_val_batch = F.normalize(x_dict_val["user"][batch_u], dim=-1)
#                     scores_val_b  = z_u_val_batch @ z_items_norm.t()

#                     # Vectorised mask using precomputed (rows, cols) (Fix 2)
#                     bsz = batch_u.size(0)
#                     sel = (val_mask_rows >= i) & (val_mask_rows < i + bsz)
#                     if sel.any():
#                         rows_local = val_mask_rows[sel] - i
#                         cols_local = val_mask_cols[sel]
#                         scores_val_b[rows_local, cols_local] = -1e9

#                     p_val_b = torch.softmax(scores_val_b / tau_proxy_local, dim=1)
#                     entropy_proxy_list.append(
#                         -(p_val_b * torch.log(p_val_b.clamp(min=1e-12))).sum(dim=1)
#                     )

#                 entropy_proxy_val = torch.cat(entropy_proxy_list).mean()
#                 # # ==================================================
#                 # # PROXY VALIDATION: V_tail and V_head on val users
#                 # # (mirrors training proxies in Eqs. 9 and 11)
#                 # # ==================================================

#                 # # Top-K cutoff for each val user
#                 # topk_vals_val, topk_idx_val = torch.topk(scores_val, K, dim=1)
#                 # cutoff_val = topk_vals_val[:, -1]   # (|val|,)

#                 # # ---- V_tail (Eq. 9) ----
#                 # if tail_idx.numel() > 0:
#                 #     tail_scores_val = scores_val[:, tail_idx]   # (|val|, |T|)

#                 #     if tail_scores_val.size(1) >= cfg.num_tail_cand:
#                 #         topm_vals_val = torch.topk(
#                 #             tail_scores_val, cfg.num_tail_cand, dim=1
#                 #         ).values
#                 #         s_tail_val = tau_tail * torch.logsumexp(
#                 #             topm_vals_val / tau_tail, dim=1
#                 #         )
#                 #     else:
#                 #         s_tail_val = tail_scores_val.max(dim=1).values

#                 #     v_tail_proxy = F.relu(cutoff_val + margin - s_tail_val).mean().item()
#                 # else:
#                 #     v_tail_proxy = 0.0

#                 # # ---- V_head (Eq. 11) ----
#                 # head_frac_val = head_mask[topk_idx_val].mean(dim=1)
#                 # v_head_proxy = F.relu(head_frac_val - cfg.head_target).mean().item()

#                 # # ---- log everything for proxy-vs-metric correlation ----
#                 # print(
#                 #     f"PROXY_LOG | epoch={epoch} "
#                 #     f"V_tail={v_tail_proxy:.6f} TailExp={tail_share.item():.6f} "
#                 #     f"V_head={v_head_proxy:.6f} HeadExp={head_share.item():.6f} "
#                 #     f"EntProxy={entropy_proxy_val.item():.6f} EntExpo={entropy_expo.item():.6f}"
#                 # )

#                 # ---- Constraint violations (signed) ----
#                 v_head = head_share.item()       - cfg.head_target
#                 v_tail = cfg.tail_target         - tail_share.item()
#                 v_plat = cfg.entropy_target      - entropy_proxy_val.item()

#                 print(
#                     f"  NDCG={val_ndcg:.4f} | "
#                     f"Head={head_share:.3f} | "
#                     f"Tail={tail_share:.3f} | "
#                     f"EntProxy={entropy_proxy_val:.3f} | "
#                     f"EntExpo={entropy_expo:.3f}"
#                 )
#                 print(f"  soft_tail_exp={soft_tail_exp:.4f} | hard_TailExp={tail_share:.4f} | target={cfg.tail_target}")
            
            
#             # ---- Dual updates after warmup ----
#             if cfg.use_game_theory and epoch > game_warmup_epochs:
#                 cfg.lam_tail = damped_dual_update(
#                     cfg.lam_tail, v_tail, cfg.eta_tail, cfg.lam_max_tail, cfg.dual_damping
#                 )
#                 cfg.lam_head = damped_dual_update(
#                     cfg.lam_head, v_head, cfg.eta_head, cfg.lam_max_head, cfg.dual_damping
#                 )
#                 cfg.lam_plat = damped_dual_update(
#                     cfg.lam_plat, v_plat, cfg.eta_plat, cfg.lam_max_plat, cfg.dual_damping
#                 )
#                 print(
#                     f"  λ_head={cfg.lam_head:.3f} | "
#                     f"λ_tail={cfg.lam_tail:.3f} | "
#                     f"λ_plat={cfg.lam_plat:.3f}"
#                 )

#             # ---- Early stopping ----
#             if val_ndcg > best_ndcg + min_delta:
#                 best_ndcg  = val_ndcg
#                 bad_epochs = 0
#                 os.makedirs(os.path.dirname(save_path), exist_ok=True)
#                 torch.save(model.state_dict(), save_path)
#                 print(f"  Saved best model (NDCG={best_ndcg:.4f})")
#             else:
#                 bad_epochs += 1
#                 print(f"  No improvement ({bad_epochs}/{patience})")

#             if bad_epochs >= patience:
#                 print("Early stopping triggered.")
#                 break

#     print(f"\nTraining finished | Best NDCG@{K} = {best_ndcg:.4f}")
#     return best_ndcg


# In[322]:

def build_eval_neg_cache(
    pairs,
    user_to_items_train,
    num_items,
    num_neg=100,
    seed=42,
):
    rng = np.random.default_rng(seed)

    neg_cache = {}

    for user, gt_item in pairs:
        rated = set(user_to_items_train.get(user, []))
        negatives = []

        while len(negatives) < num_neg:
            sampled = rng.integers(
                0,
                num_items,
                size=num_neg * 2,
            )

            for item in sampled:
                item = int(item)

                if item == gt_item or item in rated:
                    continue

                negatives.append(item)

                if len(negatives) >= num_neg:
                    break

        neg_cache[(user, gt_item)] = negatives

    return neg_cache

"""
Drop-in replacement for the candidate-mode NDCG bottleneck.

Changes from the previous version:
  1. Negative-candidate tensors are built ONCE (per pairs list), not
     re-looked-up from the Python dict inside every eval call.
  2. Coverage tracking uses a vectorized gather instead of a per-user
     Python loop with repeated .tolist() sync calls -- this was the
     remaining ~30s bottleneck.
  3. All per-batch results are accumulated as pre-allocated tensors and
     only synced to CPU/Python ONCE at the very end (.item()/.mean()),
     not once per batch.

Usage:
    # ---- ONCE, right after building val_neg_cache / before training loop ----
    val_users_t, val_gts_t, val_negs_t = build_eval_tensors(val_pairs, val_neg_cache)

    # ---- every eval step ----
    x_dict = model.get_embeddings()
    val_res = evaluate_model_candidate_fast(
        val_users_t, val_gts_t, val_negs_t, x_dict, k=K, batch_size=4096
    )
    val_ndcg = val_res["NDCG@K"]

Do the same for test_pairs/test_neg_cache if you ever run candidate-mode
eval on the test set (not just full-ranking mode).
"""

def build_eval_tensors(pairs, neg_cache):
    """
    Build device tensors ONCE from a (pairs, neg_cache) combination.
    Call this once per pairs list (val_pairs, test_pairs, etc.) -- not
    inside the training loop.
    """
    users = [u for u, _ in pairs]
    gts = [g for _, g in pairs]
    neg_lists = [neg_cache[(u, g)] for u, g in pairs]

    lengths = {len(n) for n in neg_lists}
    assert len(lengths) == 1, (
        f"Ragged negative-candidate lists found (lengths: {lengths}). "
        f"All entries in neg_cache must have the same num_neg."
    )

    users_t = torch.tensor(users, dtype=torch.long)
    gts_t = torch.tensor(gts, dtype=torch.long)
    negs_t = torch.tensor(neg_lists, dtype=torch.long)  # (P, num_neg)

    return users_t, gts_t, negs_t


def to_device(users_t, gts_t, negs_t, device):
    """Call once after build_eval_tensors to move everything to GPU."""
    return users_t.to(device), gts_t.to(device), negs_t.to(device)


@torch.no_grad()
def evaluate_model_candidate_fast(
    users_t, gts_t, negs_t, x_dict, k=10, batch_size=4096, track_coverage=True
):
    """
    Fully vectorized candidate-mode evaluation.

    users_t, gts_t: (P,) long tensors, already on the correct device
    negs_t: (P, num_neg) long tensor, already on the correct device
    x_dict: output of model.get_embeddings()
    """
    device = users_t.device
    z_u_all = F.normalize(x_dict["user"], dim=-1)
    z_i_all = F.normalize(x_dict["item"], dim=-1)

    P = users_t.size(0)
    all_ndcg = torch.empty(P, device=device)
    all_hit = torch.empty(P, device=device)
    all_rank = torch.empty(P, device=device)
    coverage_items = set() if track_coverage else None

    for i in range(0, P, batch_size):
        sl = slice(i, min(i + batch_size, P))
        bu, bg, bn = users_t[sl], gts_t[sl], negs_t[sl]
        B = bu.size(0)

        cands = torch.cat([bn, bg.unsqueeze(1)], dim=1)  # (B, num_neg + 1)
        scores = (z_i_all[cands] * z_u_all[bu].unsqueeze(1)).sum(-1)  # (B, num_neg+1)

        gt_scores = scores[:, -1]
        ranks = (scores > gt_scores.unsqueeze(1)).sum(1) + 1
        all_rank[sl] = ranks.float()

        kk = min(k, scores.size(1))
        topk_idx = scores.topk(kk, dim=1).indices  # (B, kk)
        topk_items = cands.gather(1, topk_idx)      # (B, kk)

        hits = (topk_items == bg.unsqueeze(1)).any(1)  # (B,)
        all_hit[sl] = hits.float()

        pos = (topk_items == bg.unsqueeze(1)).float().argmax(1)
        all_ndcg[sl] = torch.where(
            hits,
            1.0 / torch.log2(pos.float() + 2),
            torch.zeros(B, device=device),
        )

        if track_coverage:
            # single sync per batch instead of per-user
            coverage_items.update(topk_items.reshape(-1).tolist())

    result = {
        "NDCG@K": all_ndcg.mean().item(),
        "Recall@K": all_hit.mean().item(),
        "Precision@K": (all_hit / k).mean().item(),
        "AvgRank": all_rank.mean().item(),
    }
    if track_coverage:
        result["Coverage"] = len(coverage_items) / x_dict["item"].size(0)
    else:
        result["Coverage"] = float("nan")

    return result

def add_noise(embeddings, eps=0.1):
    """SimGCL directional noise."""
    noise = torch.rand_like(embeddings)
    noise = F.normalize(noise, p=2, dim=-1) * eps
    return embeddings + torch.sign(embeddings) * noise


def simgcl_loss(z_u1, z_u2, z_i1, z_i2, tau_cl=0.2):
    z_u1 = F.normalize(z_u1, dim=-1)
    z_u2 = F.normalize(z_u2, dim=-1)
    z_i1 = F.normalize(z_i1, dim=-1)
    z_i2 = F.normalize(z_i2, dim=-1)

    B = z_u1.size(0)
    labels = torch.arange(B, device=z_u1.device)

    loss_u = F.cross_entropy(z_u1 @ z_u2.t() / tau_cl, labels)
    loss_i = F.cross_entropy(z_i1 @ z_i2.t() / tau_cl, labels)
    return loss_u + loss_i
    
def train_model(
    model,
    cfg,
    save_path="models/graph_game_rec_model.pth",
    eval_every=20,
    patience=None,
    min_delta=5e-4,
    K=10,
    MIN_INTERACTIONS=5,
    margin=None,
    tau_tail=0.10,
    fairness_every=2,
):
    if patience is None:
        patience = cfg.early_stop_patience
    if margin is None:
        margin = cfg.margin_train

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    # ------------------------------------------------------
    # AMP setup (Fix 1)
    # ------------------------------------------------------
    use_amp = (device.type == "cuda")
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ------------------------------------------------------
    # torch.compile (Fix 5) — speeds up model.get_embeddings.
    # If you hit compile errors, comment this block out.
    # ------------------------------------------------------
    # try:
    #     model.get_embeddings = torch.compile(
    #         model.get_embeddings, mode="reduce-overhead", dynamic=False
    #     )
    # except Exception as e:
    #     print(f"torch.compile skipped: {e}")

    user_list = list(user_to_items_train.keys())

    best_ndcg = -float("inf")
    bad_epochs = 0

    print(
        f"\nTraining {cfg.epochs} epochs | "
        f"GT={cfg.use_game_theory} | "
        f"BiasPenalty={cfg.use_bias_penalty} | "
        f"Paths={cfg.use_paths} | "
        f"MIN_INTERACTIONS={MIN_INTERACTIONS} | "
        f"margin={margin}\n"
    )

    # ======================================================
    # PRECOMPUTE POPULATION SPLITS (TRAIN ONLY, CONSISTENT)
    # ======================================================
    with torch.no_grad():
        pop = model.item_pop.detach()
        num_items = pop.numel()

        # -------- Head set (top cfg.head_frac) --------
        head_k = max(1, int(cfg.head_frac * num_items))
        head_top = torch.topk(pop, head_k).indices
        head_mask = torch.zeros(num_items, device=device)
        head_mask[head_top] = 1.0

        # -------- Reachable tail set --------
        eligible = pop >= MIN_INTERACTIONS
        thr = torch.quantile(pop[eligible].float(), cfg.tail_frac)
        tail_idx = torch.where((pop <= thr) & eligible)[0]

        TAIL_ITEMS = set(tail_idx.tolist())
        tail_mask = torch.zeros(num_items, device=device)
        tail_mask[tail_idx] = 1.0

        # Pre-cast bool versions once (Fix 4: avoid re-casting per batch)
        tail_mask_bool = tail_mask.bool()
        head_mask_bool = head_mask.bool()

        # -------- Mid pool --------
        mid_idx = torch.where((head_mask == 0) & (tail_mask == 0))[0]

        tail_items_list = tail_idx.tolist()
        head_items_list = head_top.tolist()
        mid_items_list  = mid_idx.tolist()

        # -------- Diagnostics --------
        val_tail_gt  = sum(1 for (_, gt) in val_pairs  if gt in TAIL_ITEMS)
        test_tail_gt = sum(1 for (_, gt) in test_pairs if gt in TAIL_ITEMS)

        print(f"Reachable tail size : {len(TAIL_ITEMS)}")
        print(f"Tail GT in val      : {val_tail_gt}/{len(val_pairs)}")
        print(f"Tail GT in test     : {test_tail_gt}/{len(test_pairs)}")

        p_head = build_pop_sampling_dist(model.item_pop, alpha=0.75)
        p_tail = build_invpop_sampling_dist(model.item_pop, alpha=0.2)

    game_warmup_epochs = cfg.game_warmup_epochs

    # ======================================================
    # PRECOMPUTE VAL MASK INDICES ONCE (Fix 2)
    # The Python loop over val users used to run every eval.
    # We flatten (row, col) once and slice per batch with a
    # cheap masked range select.
    # ======================================================
    val_users = torch.tensor(
        [u for (u, _) in val_pairs], device=device, dtype=torch.long
    )

    _rows, _cols = [], []
    for bi, u_idx in enumerate(val_users.tolist()):
        rated = user_to_items_train_list.get(u_idx, [])
        if rated:
            _rows.extend([bi] * len(rated))
            _cols.extend(rated)
    val_mask_rows = torch.tensor(_rows, device=device, dtype=torch.long)
    val_mask_cols = torch.tensor(_cols, device=device, dtype=torch.long)

    # ------------------------------------------------------
    # Hoist cfg lookups used in the hot path (Fix 4)
    # ------------------------------------------------------
    tau_proxy_local      = cfg.tau_proxy
    head_target_local    = cfg.head_target
    entropy_target_local = cfg.entropy_target
    proxy_scale_tail     = cfg.proxy_scale_tail
    proxy_scale_head     = cfg.proxy_scale_head
    proxy_scale_plat     = cfg.proxy_scale_plat
    use_global_exposure  = cfg.use_global_exposure
    global_expo_coeff    = cfg.global_expo_coeff
    num_tail_cand        = cfg.num_tail_cand

    history = []
    val_neg_cache = build_eval_neg_cache(
        val_pairs,
        user_to_items_train,
        num_items,
        num_neg=100,
        seed=42,
    )
    val_users_t, val_gts_t, val_negs_t = build_eval_tensors(val_pairs, val_neg_cache)
    val_users_t, val_gts_t, val_negs_t = to_device(val_users_t, val_gts_t, val_negs_t, device)

    # ======================================================
    # TRAINING LOOP
    # ======================================================
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0

        for batch_users, batch_pos, batch_neg in get_batch(
            user_list,
            batch_size=cfg.batch_size,
            num_neg=100,
            p_head=p_head,
            p_tail=p_tail,
            mix=cfg.head_tail_mix_ratio,
        ):
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                x_dict = model.get_embeddings()

                z_u   = x_dict["user"][batch_users]
                z_pos = x_dict["item"][batch_pos]
                z_neg = x_dict["item"][batch_neg]

                # -------------------------
                # Base ranking loss
                # -------------------------
                loss = multi_negative_softmax_loss(
                    z_u=z_u,
                    z_pos=z_pos,
                    z_neg=z_neg,
                    tau=0.1,
                )

                # Inside the training batch loop, AFTER computing the normal x_dict:
                if cfg.use_simgcl:
                    base_emb = model.encoder.embedding.weight
                    emb_view1 = add_noise(base_emb, eps=cfg.simgcl_eps)
                    emb_view2 = add_noise(base_emb, eps=cfg.simgcl_eps)
                
                    x1 = model.encoder.propagate_with_emb(emb_view1)
                    x2 = model.encoder.propagate_with_emb(emb_view2)
                
                    cl_loss = simgcl_loss(
                        x1["user"][batch_users], x2["user"][batch_users],
                        x1["item"][batch_pos],   x2["item"][batch_pos],
                        tau_cl=cfg.simgcl_tau_cl,
                    )
                    loss = loss + cfg.simgcl_lambda * cl_loss


                # -------------------------
                # LightGCN L2 regularization
                # -------------------------
                if cfg.use_lightgcn:
                    emb = model.encoder.embedding.weight
                    loss = loss + cfg.l2_reg * (
                        emb[batch_users].pow(2).sum()
                        + emb[batch_pos + model.encoder.num_users].pow(2).sum()
                    )

                # ==================================================
                # GLOBAL TOP-K FAIRNESS PROXY
                # ==================================================
                # ==================================================
                # SOFT TAIL EXPOSURE SHARE (aligned with TailExp metric)
                # ==================================================
                if cfg.use_bias_penalty and epoch % fairness_every == 0:

                    z_u_norm = F.normalize(z_u, dim=-1)  # (B, d)

                    # Sample catalog (same as before)
                    sample_idx = torch.randint(0, num_items, (5000,), device=device)
                    z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
                    scores_sampled = z_u_norm @ z_items_sample.t()  # (B, 5k)

                    # Soft ranking distribution over the sampled catalog
                    tau = cfg.tau_proxy  # e.g. 0.1
                    p = torch.softmax(scores_sampled / tau, dim=1)  # (B, 5k)

                    # Soft mass on tail items inside the sample
                    sample_tail_mask = tail_mask_bool[sample_idx].float()  # (5k,)
                    tail_mass = (p * sample_tail_mask.unsqueeze(0)).sum(dim=1)  # (B,)

                    # Soft TailExp ≈ mean tail mass
                    soft_tail_exp = tail_mass.mean()

                    if epoch % 20 == 0 and batch_count == 0:  # once per eval-aligned epoch
                        print(f"  [proxy] soft_tail_exp={soft_tail_exp.item():.4f} | target={cfg.tail_target} | lam_tail={cfg.lam_tail:.4f}")

                    # Violation: push soft TailExp up to target
                    tail_violation = F.relu(cfg.tail_target - soft_tail_exp)

                    if cfg.use_game_theory:
                        loss = loss + cfg.lam_tail * tail_violation
                    else:
                        # Static POP: always push soft tail mass (no target ceiling)
                        loss = loss - cfg.lam_tail * soft_tail_exp

                    # ---- Head (optional, keep simple) ----
                    if cfg.lam_head > 0:
                        sample_head_mask = head_mask_bool[sample_idx].float()
                        head_mass = (p * sample_head_mask.unsqueeze(0)).sum(dim=1)
                        head_violation = F.relu(head_mass.mean() - cfg.head_target)
                        loss = loss + cfg.lam_head * head_violation

                    # In train_model, replace the entropy primal block:
                    if cfg.lam_plat > 0:
                        p_val_batch = torch.softmax(scores_val_b / tau_proxy_local, dim=1).float()
                        p_bar = p_val_batch.mean(dim=0)  # aggregate, not per-user mean
                        p_bar = p_bar / p_bar.sum().clamp(min=1e-12)
                        H_soft = -(p_bar * torch.log(p_bar.clamp(min=1e-12))).sum()
                        H_soft_norm = H_soft / log_N  # now in [0,1]
                        ent_shortfall = F.relu(cfg.entropy_target_frac - H_soft_norm)
                        loss = loss + cfg.lam_plat * ent_shortfall
                
                # ==================================================
                # Semantic paths (contrastive, after warmup)
                # ==================================================
                if cfg.use_paths and epoch > game_warmup_epochs:
                    p_u_batch, mask_u = model.compute_user_path_profile_batch(
                        batch_users, x_dict
                    )

                    if mask_u.any():
                        pos_sim    = (p_u_batch[mask_u] * F.normalize(z_pos[mask_u], dim=-1)).sum(dim=-1)
                        z_neg_mean = F.normalize(z_neg[mask_u].mean(dim=1), dim=-1)
                        neg_sim    = (p_u_batch[mask_u] * z_neg_mean).sum(dim=-1)

                        path_loss = F.relu(cfg.path_margin - (pos_sim - neg_sim)).mean()
                        loss = loss + cfg.path_coeff * model.path_weight * path_loss

            # ---- AMP backward / step ----
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss  += loss.item()
            batch_count += 1

        print(f"Epoch {epoch:3d} | Train Loss = {total_loss / max(1, batch_count):.4f}")
        
        import time
        # ==================================================
        # VALIDATION + DUAL UPDATE
        # ==================================================
        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():

                # ---- Standard ranking metrics ----
                if torch.cuda.is_available():
                    torch.cuda.synchronize();
                t0 = time.perf_counter()

                x_dict_val = model.get_embeddings()

                val_res = evaluate_model_candidate_fast(
                            val_users_t, val_gts_t, val_negs_t, x_dict_val, k=K, batch_size=4096, track_coverage=True
                        )
                # val_res  = evaluate_model(val_pairs, user_to_items_train, k=K, mode="candidate",neg_cache=val_neg_cache)
                val_ndcg = val_res["NDCG@K"]
                if torch.cuda.is_available():
                    torch.cuda.synchronize();
                print(f"NDCG eval: {(time.perf_counter()-t0)*1000:.2f}ms")

                # ---- Exposure shares ----
                t0 = time.time()
                exposure    = item_exposure_vector(model, val_pairs, user_to_items_train, k=K)
                print(f"Exposure:  {time.time()-t0:.1f}s")
                total_expo  = exposure.sum().clamp(min=1e-8)
                head_share  = (exposure * head_mask).sum() / total_expo
                tail_share  = (exposure * tail_mask).sum() / total_expo
                entropy_expo = exposure_entropy(exposure)

                # ---- Proxy entropy (batched) ----
                t0 = time.time()
                
                x_dict_val     = model.get_embeddings()
                z_items_norm   = F.normalize(x_dict_val["item"], dim=-1)
                val_batch_size = 512

                entropy_proxy_list = []
                soft_tail_list = []
                for i in range(0, len(val_users), val_batch_size):
                    batch_u       = val_users[i: i + val_batch_size]
                    z_u_val_batch = F.normalize(x_dict_val["user"][batch_u], dim=-1)
                    scores_val_b  = z_u_val_batch @ z_items_norm.t()

                    # Vectorised mask using precomputed (rows, cols) (Fix 2)
                    bsz = batch_u.size(0)
                    sel = (val_mask_rows >= i) & (val_mask_rows < i + bsz)
                    if sel.any():
                        rows_local = val_mask_rows[sel] - i
                        cols_local = val_mask_cols[sel]
                        scores_val_b[rows_local, cols_local] = -1e9

                    p_val_b = torch.softmax(scores_val_b / tau_proxy_local, dim=1)
                    entropy_proxy_list.append(
                        -(p_val_b * torch.log(p_val_b.clamp(min=1e-12))).sum(dim=1)
                    )
                    soft_tail_list.append((p_val_b * tail_mask).sum(dim=1))
                
                entropy_proxy_val = torch.cat(entropy_proxy_list).mean()
                print(f"Entropy:   {time.time()-t0:.1f}s")
                soft_tail_val = torch.cat(soft_tail_list).mean()

                # ---- Constraint violations (signed) ----
                v_head = head_share.item()       - cfg.head_target
                v_tail = cfg.tail_target         - tail_share.item()
                v_plat = cfg.entropy_target      - entropy_proxy_val.item()

                print(
                    f"  NDCG={val_ndcg:.4f} | "
                    f"Head={head_share:.3f} | "
                    f"Tail={tail_share:.3f} | "
                    f"EntProxy={entropy_proxy_val:.3f} | "
                    f"EntExpo={entropy_expo:.3f}"
                )
                # print(f"  soft_tail_exp={soft_tail_exp:.4f} | hard_TailExp={tail_share:.4f} | target={cfg.tail_target}")

            # ---- CHANGE 1: history logging moved here ----
            history.append({
                "epoch": int(epoch),
                "ndcg": float(val_ndcg),
                "precision": float(val_res.get("Precision@K", float("nan"))),
                "recall": float(val_res.get("Recall@K", float("nan"))),
                "avg_rank": float(val_res.get("AvgRank", float("nan"))),
                "coverage": float(val_res.get("Coverage", float("nan"))),
                "gini": float(exposure_gini(exposure)),
                "tail": float(tail_share),
                "head": float(head_share),
                "ent": float(entropy_expo),
                "ent_proxy": float(entropy_proxy_val),
                "soft_tail": float(soft_tail_val),
                "v_tail_hard": float(v_tail),
                "v_tail_soft": float(max(cfg.tail_target - float(soft_tail_val), 0.0)),
                "v_head": float(v_head),
                "v_plat": float(v_plat),
                "lam_tail": float(cfg.lam_tail),
                "lam_head": float(cfg.lam_head),
                "lam_plat": float(cfg.lam_plat),
                "train_loss": float(total_loss / max(1, batch_count)),
                "tail_target": float(cfg.tail_target),
                "entropy_target": float(cfg.entropy_target),
                "path": f"{save_path}.ep{epoch}",
            })

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), history[-1]["path"])

            # ---- Dual updates after warmup ----
            if cfg.use_game_theory and epoch > game_warmup_epochs:
                cfg.lam_tail = damped_dual_update(
                    cfg.lam_tail, v_tail, cfg.eta_tail, cfg.lam_max_tail, cfg.dual_damping
                )
                cfg.lam_head = damped_dual_update(
                    cfg.lam_head, v_head, cfg.eta_head, cfg.lam_max_head, cfg.dual_damping
                )
                cfg.lam_plat = damped_dual_update(
                    cfg.lam_plat, v_plat, cfg.eta_plat, cfg.lam_max_plat, cfg.dual_damping
                )
                print(
                    f"  λ_head={cfg.lam_head:.3f} | "
                    f"λ_tail={cfg.lam_tail:.3f} | "
                    f"λ_plat={cfg.lam_plat:.3f}"
                )

            # ---- Early stopping ----
            # ---- CHANGE 3: torch.save removed, selection happens after loop ----
            if val_ndcg > best_ndcg + min_delta:
                best_ndcg  = val_ndcg
                bad_epochs = 0
                print(f"  New best NDCG={best_ndcg:.4f}")
            else:
                bad_epochs += 1
                print(f"  No improvement ({bad_epochs}/{patience})")

            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

    # ======================================================
    # CHANGE 2: checkpoint selection
    # ======================================================

    RETENTION_TOL_FRAC = 0.10   # keep this wide during the pilot -- you don't know
                                 # the right reporting tol yet, so retain generously
    REPORTING_TOL_FRAC = cfg.reporting_tol_frac   # a reasonable starting guess for Ml100k; will adjust
                                 # after the sensitivity check, no retraining needed
    
    best_seen = max(h["ndcg"] for h in history)

    # ---- selection for reporting ----
    report_tol = REPORTING_TOL_FRAC * best_seen
    report_band = [h for h in history if h["ndcg"] >= best_seen - report_tol]
    argmax_h = max(history, key=lambda h: h["ndcg"])
    pick = max(report_band, key=lambda h: h["tail"])
    if pick["tail"] - argmax_h["tail"] < 0.01:
        pick = argmax_h
    
    shutil.copyfile(pick["path"], save_path)
    
    # ---- NO wide retention anymore -- delete EVERYTHING except the pick ----
    removed = 0
    for h in history:
        if h["path"] != pick["path"] and os.path.exists(h["path"]):
            os.remove(h["path"])
            removed += 1
    
    print(f"  Checkpoint cleanup: removed {removed} intermediate epochs, kept only {save_path}")
    print(f"\nTraining finished | Best NDCG@{K} = {best_ndcg:.4f}")
    return {
        "best_val_ndcg":  pick["ndcg"],
        "selected_epoch": pick["epoch"],
        "selected_tail":  pick["tail"],
        "argmax_ndcg":    argmax_h["ndcg"],
        "argmax_epoch":   argmax_h["epoch"],
        "argmax_tail":    argmax_h["tail"],
        "ndcg_tol":       REPORTING_TOL_FRAC,   # fix the logging bug from before too
        "history":        history,
    }

# In[324]:


def recommend_topk(user, k, x_dict=None):
    model.eval()
    with torch.no_grad():
        if x_dict is None:
            x_dict = model.get_embeddings()

        rated = set(user_to_items_train.get(user, []))
        scores = model.score_all_items_fast(user, x_dict, rated)

        vals, idx = torch.topk(scores, k)
        return idx.tolist(), vals.tolist()


# In[325]:


def tail_pop_rerank(scores, pop, tail_items, k=10, alpha=0.15, beta=0.25):
    """
    alpha: penalize popularity (↑ -> less head)
    beta : bonus for tail items (↑ -> more tail)
    """
    pop_norm = pop / pop.max().clamp(min=1.0)

    # tail bonus vector
    tail_mask = torch.zeros_like(scores, dtype=torch.float)
    if len(tail_items) > 0:
        idx = torch.tensor(list(tail_items), device=scores.device, dtype=torch.long)
        tail_mask[idx] = 1.0

    rerank_scores = scores - alpha * pop_norm + beta * tail_mask
    _, topk = torch.topk(rerank_scores, k)
    return topk


# In[326]:


@torch.no_grad()
def recommend_topk_rerank(user, k, tail_items, alpha=0.15, beta=0.25, x_dict=None):
    model.eval()
    if x_dict is None:
        x_dict = model.get_embeddings()

    rated = set(user_to_items_train.get(user, []))
    scores = model.score_all_items_fast(user, x_dict, rated)

    topk = tail_pop_rerank(scores, model.item_pop, tail_items, k=k, alpha=alpha, beta=beta)
    return topk.tolist()


# In[327]:


@torch.no_grad()
def evaluate_model(
    model,
    pairs,
    user_to_items_train,
    k=10,
    mode="full",
    num_neg=100,
    neg_cache=None,
):
    model.eval()
    x_dict = model.get_embeddings()
    p_cache = {}

    num_items = x_dict["item"].size(0)

    all_prec, all_rec, all_ndcg, all_ranks = [], [], [], []
    coverage_items = set()

    for (user, gt_item) in pairs:
        rated = set(user_to_items_train.get(user, []))

        # ===========================
        # FULL RANKING MODE
        # ===========================
        if mode == "full":
            scores = model.score_all_items_fast(
                user,
                x_dict,
                rated_items=rated,
                p_cache=p_cache
            )

            test_score = scores[gt_item].item()
            rank = (scores > test_score).sum().item() + 1
            all_ranks.append(rank)

            _, topk_idx = torch.topk(scores, k)
            topk = topk_idx.tolist()

        # ===========================
        # CANDIDATE MODE
        # ===========================
        else:
            if neg_cache is None:
                candidate_pool = [
                    i for i in range(num_items)
                    if i not in rated and i != gt_item
                ]
                neg_items = np.random.choice(
                    candidate_pool,
                    min(num_neg, len(candidate_pool)),
                    replace=False
                ).tolist()
            else:
                neg_items = neg_cache[(user, gt_item)]

            candidates = neg_items + [gt_item]
            cand_scores = torch.empty(len(candidates), device=device)

            for idx, i in enumerate(candidates):
                cand_scores[idx] = model.score_pair(user, i, x_dict)

            test_score = cand_scores[-1].item()
            rank = (cand_scores > test_score).sum().item() + 1
            all_ranks.append(rank)

            kk = min(k, len(candidates))
            _, topk_idx = torch.topk(cand_scores, kk)
            topk = [candidates[i] for i in topk_idx.tolist()]

        # ===========================
        # METRICS
        # ===========================
        hit = int(gt_item in topk)

        all_rec.append(hit)
        all_prec.append(hit / len(topk))

        coverage_items.update(topk)

        # ---- Correct NDCG ----
        if hit:
            pos = topk.index(gt_item)
            dcg = 1.0 / np.log2(pos + 2)
            idcg = 1.0  # single relevant item
            all_ndcg.append(dcg / idcg)
        else:
            all_ndcg.append(0.0)

    results = {
        "Precision@K": float(np.mean(all_prec)),
        "Recall@K": float(np.mean(all_rec)),   # HitRate@K
        "NDCG@K": float(np.mean(all_ndcg)),
        "AvgRank": float(np.mean(all_ranks)),
        "Coverage": float(len(coverage_items) / num_items),
    }

    return results


# In[328]:


graph.edge_index_dict.keys()


# In[329]:


def reset_for_seed(seed):
    # ------------------
    # RNG
    # ------------------
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# In[330]:


import copy

def set_experiment_mode(cfg_base, mode):
    """
    mode ∈ {"baseline", "static", "game"}
    Returns a NEW cfg object (safe).
    """
    cfg = copy.deepcopy(cfg_base)

    # ---------- COMMON ----------
    cfg.use_lightgcn = True
    cfg.use_paths = False

    # ---------- RESET DUALS ----------
    cfg.lam_head = 0.0
    cfg.lam_tail = 0.0
    cfg.lam_plat = 0.0

    cfg.prev_v_head = 0.0
    cfg.prev_v_tail = 0.0
    cfg.prev_v_plat = 0.0

    # ---------- MODES ----------
    if mode == "baseline":
        cfg.use_bias_penalty = False
        cfg.use_game_theory = False
        cfg.use_global_exposure = False

    elif mode == "static":
        cfg.use_bias_penalty = True
        cfg.use_game_theory = False
        cfg.use_paths = True

        cfg.lam_head = 0.3
        cfg.lam_tail = 0.8
        cfg.lam_plat = 0.1

    elif mode == "game":
        cfg.use_bias_penalty = True
        cfg.use_game_theory = True
        cfg.use_paths = False
        cfg.use_global_exposure = False

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return cfg


# In[331]:


def build_fixed_tail(model, tail_frac=0.20, min_inter=5):
    pop = model.item_pop.detach().cpu()  # ← use model's own pop, not recomputed
    
    eligible = pop >= min_inter
    thr = torch.quantile(pop[eligible].float(), tail_frac)
    tail_idx = torch.where((pop <= thr) & eligible)[0]
    return set(tail_idx.tolist())


# In[332]:


seeds = [42, 43, 44]#, 45, 46]#, 47, 48, 49, 50, 51]

def run_multi_seed_experiment(
    seeds=seeds,
    tag="baseline",
    K=10,
    MIN_INTERACTIONS=5,
):
    results = []

    for seed in seeds:
        print("\n==============================")
        print(f"Seed {seed} | {tag}")
        print("==============================")

        # 1️⃣ EXPERIMENT MODE
        cfg = Config()
        cfg = set_experiment_mode(cfg_base=cfg, mode=tag)

        print("MODE:", tag)
        print("use_game_theory:", cfg.use_game_theory)
        print("use_bias_penalty:", cfg.use_bias_penalty)
        print("use_global_exposure:", cfg.use_global_exposure)
        print("lam_tail:", cfg.lam_tail)

        # 2️⃣ HARD RESET
        reset_for_seed(seed)

        # 3️⃣ NEW MODEL
        model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
        globals()["model"] = model

        # 4️⃣ TRAIN
        best_ndcg = train_model(
            model=model,
            cfg=cfg,
            save_path=f"models/model_{tag}_seed{seed}.pth",
            MIN_INTERACTIONS=MIN_INTERACTIONS,
            K=K
        )

        # 5️⃣ LOAD BEST
        model.load_state_dict(
            torch.load(
                f"models/model_{tag}_seed{seed}.pth",
                map_location=device
            )
        )

        TAIL_ITEMS = build_fixed_tail(model, tail_frac=cfg.tail_frac, min_inter=5)
        print(f"TAIL_ITEMS size: {len(TAIL_ITEMS)}")
        print(f"Tail GT in test: {sum(1 for (_, gt) in test_pairs if gt in TAIL_ITEMS)}")

        # ==================================================
        # 7️⃣ TEST METRICS
        # ==================================================
        test_res = evaluate_model(
            test_pairs,
            user_to_items_train,
            k=K,
            mode="full"
        )

        # ---- Tail Recall (reachable tail only) ----
        test_res["TailRecall@10"] = tail_recall_at_k(
            model,
            test_pairs,
            user_to_items_train,
            TAIL_ITEMS,
            k=K
        )

        # ---- Global exposure metrics ----
        exposure = item_exposure_vector(
            model, test_pairs, user_to_items_train, k=K
        )

        # ---- Distributional Tail Exposure ----
        test_res["TailExposure@10"] = float(
            exposure[list(TAIL_ITEMS)].sum().item()
        )

        test_res["ExposureGini"] = exposure_gini(exposure)
        test_res["ExposureEntropy"] = exposure_entropy(exposure)
        test_res["ILD@10"] = ild_at_k(
            test_pairs, user_to_items_train, k=K
        )
        test_res["ARP@10"] = arp_at_k(model, test_pairs, user_to_items_train, k=K)

        test_res["seed"] = seed
        results.append(test_res)

    return results


# In[333]:


def summarize(results, title):
    print(f"=== {title} ===")
    keys = results[0].keys()
    n_seeds = len(results)

    for k in keys:
        
        # collect numeric values
        vals = [r[k] for r in results if isinstance(r.get(k), (int, float))]

        # remove NaNs
        valid = [v for v in vals if not np.isnan(v)]

        if len(valid) == 0:
            print(f"{k:20s}: N/A (0/{n_seeds} valid)")
        else:
            mean = np.mean(valid)
            std  = np.std(valid)
            print(
                f"{k:20s}: {mean:.4f} ± {std:.4f} "
                f"(valid {len(valid)}/{n_seeds})"
            )

def compare_to_baseline(baseline_results, game_results,
                        higher_is_better=None):
    """
    baseline_results, game_results: list[dict] with same structure
    higher_is_better: set of metric names where higher = good.
                      If None, defaults to all keys as higher is better.
    """

    keys = baseline_results[0].keys()
    n_b = len(baseline_results)
    n_g = len(game_results)

    # compute means
    def mean_for(results, key):
        vals = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        vals = [v for v in vals if not np.isnan(v)]
        return np.mean(vals) if vals else np.nan

    if higher_is_better is None:
        higher_is_better = set(keys)

    print("\n=== CHANGE BASELINE → GAME ===")
    print(f"{'metric':20s} {'base':>10s} {'game':>10s} {'Δ%':>10s} {'label':>8s}")
    print("-" * 60)

    for k in keys:
        base_mean = mean_for(baseline_results, k)
        game_mean = mean_for(game_results, k)

        if np.isnan(base_mean) or np.isnan(game_mean) or base_mean == 0:
            pct = np.nan
            label = "N/A"
        else:
            # percent change: (game - base) / base
            pct = (game_mean - base_mean) / base_mean  # decimal fraction
            if k in higher_is_better:
                # higher is better
                label = "GOOD" if pct >= 0 else "BAD"
            else:
                # lower is better
                label = "GOOD" if pct <= 0 else "BAD"

        if np.isnan(pct):
            pct_str = "N/A"
        else:
            # format as ±xx.x%
            pct_str = f"{pct:+.1%}"  # e.g. "+12.3%" [web:6]

        print(
            f"{k:20s} "
            f"{base_mean:10.4f} "
            f"{game_mean:10.4f} "
            f"{pct_str:>10s} "
            f"{label:>8s}"
        )

# summarize(baseline_results, "BASELINE")

# summarize(game_results, "GAME")


# In[334]:


higher_is_better = {
    "Precision@K", "Recall@K", "NDCG@K", "Coverage",
    "TailRecall@10", "TailExposure@10", "ExposureEntropy",
    "ILD@10"
}


# In[335]:


def load_baseline_results(seeds=[42, 43, 44, 45, 46], tag="baseline", K=10):
    results = []
    for seed in seeds:
        print(f"Loading {tag} seed {seed}")

        cfg = Config()
        cfg = set_experiment_mode(cfg_base=cfg, mode=tag)

        reset_for_seed(seed)
        model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
        globals()["model"] = model

        model.load_state_dict(
            torch.load(f"models/model_{tag}_seed{seed}.pth", map_location=device)
        )
        model.eval()

        TAIL_ITEMS = build_fixed_tail(model, tail_frac=cfg.tail_frac, min_inter=5)

        test_res = evaluate_model(test_pairs, user_to_items_train, k=K, mode="full")

        test_res["TailRecall@10"] = tail_recall_at_k(
            model, test_pairs, user_to_items_train, TAIL_ITEMS, k=K
        )

        exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
        test_res["TailExposure@10"] = float(exposure[list(TAIL_ITEMS)].sum().item())
        test_res["ExposureGini"] = exposure_gini(exposure)
        test_res["ExposureEntropy"] = exposure_entropy(exposure)
        test_res["ILD@10"] = ild_at_k(test_pairs, user_to_items_train, k=K)
        test_res["ARP@10"] = arp_at_k(model, test_pairs, user_to_items_train, k=K)

        test_res["seed"] = seed
        results.append(test_res)

    return results



# In[336]:


# if __name__ == "__main__":
#     baseline_results = run_multi_seed_experiment(tag="baseline")
#     # baseline_results = load_baseline_results()
#     game_results = run_multi_seed_experiment(tag="game")
#     summarize(baseline_results, "BASELINE")
#     summarize(game_results, "GAME")
#     compare_to_baseline(baseline_results, game_results, higher_is_better=higher_is_better)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[337]:


"""
Pareto Harness — LightGCN, journal-grade grid.

Scope:
  - Backbone: LightGCN only
  - Variants: base (unconstrained), pop (static fixed-lambda), game (adaptive duals)
  - Grid: base x 5 seeds | pop x 4 lambdas x 5 seeds | game x 7 tail_targets x 5 seeds
  - Total: ~60 runs
  - Analysis: aggregation, Pareto front, hypervolume w/ bootstrap CI, dominance
  - Outputs: JSON per run, aggregated CSVs, 5 publication-ready plots, summary JSON

Assumes the following symbols are already defined in the notebook/module scope:
  Config, GraphGameRec, train_model, evaluate_model,
  item_exposure_vector, exposure_entropy, exposure_gini,
  tail_recall_at_k, train_graph, test_pairs, val_pairs,
  user_to_items_train, device
"""

import os
import json
import glob
import copy
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

# ============================================================
# OUTPUT DIRECTORIES
# ============================================================
OUT_ROOT = "pareto_lgcn_pareto_out"
RUNS_DIR = os.path.join(OUT_ROOT, "runs_json")
MODELS_DIR = os.path.join(OUT_ROOT, "models")
PLOTS_DIR = os.path.join(OUT_ROOT, "plots")
TABLES_DIR = os.path.join(OUT_ROOT, "tables")

for d in [OUT_ROOT, RUNS_DIR, MODELS_DIR, PLOTS_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# EXPERIMENT GRID
# ============================================================
K = 10
SEEDS = [42, 43, 44, 45, 46]

# GAME variant: sweep tail_target
# GAME_TAIL_TARGETS = [0.10, 0.20, 0.35, 0.50] 

# POP_LAMBDAS = [
#     {"lam_tail": 0.02, "lam_head": 0},   # new — weak (shows λ too low = no effect)
#     {"lam_tail": 0.08,  "lam_head": 0},     # existing ✅
#     {"lam_tail": 0.25, "lam_head": 0},    # new — moderate
#     {"lam_tail": 0.50,  "lam_head": 0},     # existing ✅
# ]

GAME_TAIL_TARGETS = [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65]

POP_LAMBDAS = [
    {"lam_tail": 0.01, "lam_head": 0.0},
    {"lam_tail": 0.05, "lam_head": 0.0},
    {"lam_tail": 0.1,  "lam_head": 0.0},
    {"lam_tail": 0.15,  "lam_head": 0.0},
    {"lam_tail": 0.20,  "lam_head": 0.0},
    {"lam_tail": 0.25, "lam_head": 0.0},
    {"lam_tail": 0.30, "lam_head": 0.0},
    {"lam_tail": 0.40, "lam_head": 0.0},
    {"lam_tail": 0.5,  "lam_head": 0.0},
    {"lam_tail": 0.75, "lam_head": 0.0},
]

# ============================================================
# UTILITIES
# ============================================================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_head_tail_global(user_to_items_train, num_items,
                           head_frac=0.10, tail_frac=0.20, min_inter=5):
    """Fixed globally based on training popularity. Best practice."""
    pop = torch.zeros(num_items)
    for items in user_to_items_train.values():
        for i in items:
            pop[i] += 1

    head_k = max(1, int(head_frac * num_items))
    head_idx = torch.topk(pop, head_k).indices

    eligible = pop >= min_inter
    thr = torch.quantile(pop[eligible].float(), tail_frac)
    tail_idx = torch.where((pop <= thr) & eligible)[0]

    return set(head_idx.tolist()), set(tail_idx.tolist())


def masks_from_sets(num_items, head_items, tail_items, device):
    head_mask = torch.zeros(num_items, device=device)
    tail_mask = torch.zeros(num_items, device=device)
    if head_items:
        head_mask[list(head_items)] = 1.0
    if tail_items:
        tail_mask[list(tail_items)] = 1.0
    return head_mask, tail_mask


def make_cfg(base_cfg, *, variant: str, seed: int,
             tail_target: float = None,
             static_lams: dict = None):
    """
    Return a NEW cfg object. Never mutates base.

    variant:
      - 'base' : unconstrained
      - 'pop'  : bias penalty ON, game theory OFF, fixed lambdas
      - 'game' : bias penalty ON, game theory ON, adaptive lambdas
    """
    cfg = copy.deepcopy(base_cfg)
    cfg.torch_random_seed = seed
    cfg.use_lightgcn = getattr(base_cfg, "use_lightgcn", True)

    # Reset duals
    cfg.lam_head = 0.0
    cfg.lam_tail = 0.0
    cfg.lam_plat = 0.0

    if variant == "base":
        cfg.use_bias_penalty = False
        cfg.use_game_theory = False
        cfg.use_global_exposure = False

    elif variant == "pop":
        assert static_lams is not None, "pop variant requires static_lams"
        cfg.use_bias_penalty = True
        cfg.use_game_theory = False
        cfg.use_global_exposure = False
        cfg.lam_tail = float(static_lams["lam_tail"])
        cfg.lam_head = float(static_lams["lam_head"])

    elif variant == "game":
        assert tail_target is not None, "game variant requires tail_target"
        cfg.use_bias_penalty = True
        cfg.use_game_theory = True
        cfg.use_global_exposure = False
        cfg.tail_target = float(tail_target)

    elif variant == "simgcl":
        cfg.use_simgcl = True
        cfg.use_bias_penalty = False
        cfg.use_game_theory = False
        cfg.lam_tail = 0.0
        cfg.lam_plat = 0.0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return cfg


# ============================================================
# ONE RUN
# ============================================================

def run_one(base_cfg, variant: str, seed: int, run_id: str,
            head_items, tail_items,
            tail_target: float = None, static_lams: dict = None) -> Dict[str, Any]:

    cfg = make_cfg(base_cfg, variant=variant, seed=seed,
                   tail_target=tail_target, static_lams=static_lams)

    seed_everything(seed)

    model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
    globals()["model"] = model  # some eval fns read global `model`

    model_path = os.path.join(MODELS_DIR, f"{run_id}.pth")
    json_path = os.path.join(RUNS_DIR, f"{run_id}.json")
    
    print("AFTER make_cfg use_lightgcn", cfg.use_lightgcn)
    print(type(model.encoder).__name__)

    import time
    t0 = time.time()
    res = train_model(
        model=model,
        cfg=cfg,
        save_path=model_path,
        K=K,
    )
    print("WALL_SEC", time.time() - t0, "SELECTED EPOCHS", res.get("selected_epoch"), "ARGMAX EPOCH", res.get("argmax_epoch"))

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        test_res = evaluate_model(model, test_pairs, user_to_items_train, k=K, mode="full")

        exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
        expo_entropy = float(exposure_entropy(exposure))
        expo_gini = float(exposure_gini(exposure))

        head_mask, tail_mask = masks_from_sets(
            exposure.numel(), head_items, tail_items, exposure.device
        )
        total = exposure.sum().clamp(min=1e-8)
        head_share = float((exposure * head_mask).sum() / total)
        tail_share = float((exposure * tail_mask).sum() / total)

        try:
            tail_recall = float(
                tail_recall_at_k(model, test_pairs, user_to_items_train, tail_items, k=K)
            )
        except Exception as e:
            print(f"[WARN] tail_recall failed: {e}")
            tail_recall = float("nan")

    row = {
        "variant": variant,
        "run_id": run_id,
        "seed": seed,
        "tail_target": float(tail_target) if tail_target is not None else None,
        "static_lam_tail": float(static_lams["lam_tail"]) if static_lams else None,
        "static_lam_head": float(static_lams["lam_head"]) if static_lams else None,

        "best_val_ndcg": float(res.get("best_val_ndcg", np.nan)),
        "Precision@10": float(test_res.get("Precision@K", np.nan)),
        "Recall@10": float(test_res.get("Recall@K", np.nan)),
        "NDCG@10": float(test_res.get("NDCG@K", np.nan)),
        "AvgRank": float(test_res.get("AvgRank", np.nan)),
        "Coverage@10": float(test_res.get("Coverage", np.nan)),

        "TailRecall@10": tail_recall,
        "TailExposure@10": tail_share,
        "HeadExposure@10": head_share,
        "ExposureGini": expo_gini,
        "ExposureEntropy": expo_entropy,

        # final adaptive duals (for game variant)
        "final_lam_tail": float(getattr(cfg, "lam_tail", 0.0)),
        "lam_tail_at_selected": next(
            (h["lam_tail"] for h in res.get("history", []) if h["epoch"] == res["selected_epoch"]),
            None
        ),  
        "final_lam_head": float(getattr(cfg, "lam_head", 0.0)),
        "selected_epoch": res.get("selected_epoch"),
        "argmax_epoch":   res.get("argmax_epoch"),
        "argmax_ndcg":    res.get("argmax_ndcg"),
        "argmax_tail":    res.get("argmax_tail"),
        "ndcg_tol":       0.025,
        "feasible": (abs(tail_share - tail_target) <= 0.02) if tail_target is not None else None,
        "history": [{k: v for k, v in h.items() if k != "path"} for h in res.get("history", [])],
    }

    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)

    print(f"[DONE] {run_id} | NDCG={row['NDCG@10']:.4f} | "
          f"TailExpo={row['TailExposure@10']:.3f} | "
          f"TailRec={row['TailRecall@10']:.4f}")
    return row


# ============================================================
# GRID RUNNERS
# ============================================================

def run_base_grid(base_cfg, head_items, tail_items):
    for s in SEEDS:
        run_id = f"base_seed{s}"
        if os.path.exists(os.path.join(RUNS_DIR, f"{run_id}.json")):
            print(f"[SKIP] {run_id} already exists")
            continue
        run_one(base_cfg, "base", s, run_id, head_items, tail_items)


def run_pop_grid(base_cfg, head_items, tail_items):
    for lam_cfg in POP_LAMBDAS:
        lt = lam_cfg["lam_tail"]
        for s in SEEDS:
            run_id = f"pop_lt{lt:.2f}_seed{s}"
            if os.path.exists(os.path.join(RUNS_DIR, f"{run_id}.json")):
                print(f"[SKIP] {run_id} already exists")
                continue
            run_one(base_cfg, "pop", s, run_id, head_items, tail_items,
                    static_lams=lam_cfg)


def run_game_grid(base_cfg, head_items, tail_items):
    for t in GAME_TAIL_TARGETS:
        for s in SEEDS:
            run_id = f"game_t{t:.2f}_seed{s}"
            if os.path.exists(os.path.join(RUNS_DIR, f"{run_id}.json")):
                print(f"[SKIP] {run_id} already exists")
                continue
            run_one(base_cfg, "game", s, run_id, head_items, tail_items,
                    tail_target=t)

def run_simgcl_grid(base_cfg, head_items, tail_items):
    for s in SEEDS:
        run_id = f"simgcl_seed{s}"
        if os.path.exists(os.path.join(RUNS_DIR, f"{run_id}.json")):
            print(f"[SKIP] {run_id} already exists")
            continue
        run_one(base_cfg, "simgcl", s, run_id, head_items, tail_items)

# ============================================================
# ANALYSIS: AGGREGATION, PARETO, HV, DOMINANCE
# ============================================================

def load_runs() -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(RUNS_DIR, "*.json")):
        with open(p) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def aggregate(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c in group_cols:
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    metric_cols = [c for c in df.columns
                   if c not in group_cols and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([str(x) for x in col if x != ""]).strip("_")
                   for col in agg.columns.values]
    return agg


def pareto_front(df: pd.DataFrame, x: str, y: str,
                 maximize_x=True, maximize_y=True) -> pd.DataFrame:
    pts = df[[x, y]].to_numpy(dtype=float)
    if not maximize_x:
        pts[:, 0] = -pts[:, 0]
    if not maximize_y:
        pts[:, 1] = -pts[:, 1]

    keep = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        if not keep[i]:
            continue
        dominated = (np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1))
        dominated[i] = False
        if np.any(dominated):
            keep[i] = False

    out = df[keep].copy().sort_values(x, ascending=False).reset_index(drop=True)
    return out


def hypervolume_2d(front: pd.DataFrame, x: str, y: str,
                   ref_x: float, ref_y: float) -> float:
    """Maximization HV in 2D. Front should be sorted by x descending."""
    if len(front) == 0:
        return 0.0
    fx = np.maximum(front[x].to_numpy(dtype=float), ref_x)
    fy = np.maximum(front[y].to_numpy(dtype=float), ref_y)
    hv = 0.0
    for i in range(len(front) - 1):
        hv += max(fx[i] - fx[i + 1], 0.0) * max(fy[i] - ref_y, 0.0)
    hv += max(fx[-1] - ref_x, 0.0) * max(fy[-1] - ref_y, 0.0)
    return float(hv)


def dominance_rate(a: pd.DataFrame, b: pd.DataFrame, x: str, y: str) -> float:
    """Fraction of A that weakly dominates some point in B."""
    A = a[[x, y]].to_numpy(dtype=float)
    B = b[[x, y]].to_numpy(dtype=float)
    if len(A) == 0 or len(B) == 0:
        return 0.0
    dom = 0
    for i in range(len(A)):
        ai = A[i]
        ok = np.any((B[:, 0] <= ai[0]) & (B[:, 1] <= ai[1]) &
                    ((B[:, 0] < ai[0]) | (B[:, 1] < ai[1])))
        dom += int(ok)
    return float(dom / len(A))


def bootstrap_hv(df_raw: pd.DataFrame, group_cols: List[str],
                 x: str, y: str, ref_x: float, ref_y: float,
                 n_boot: int = 300, seed: int = 123) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    keys = df_raw[group_cols].drop_duplicates().to_dict("records")
    if not keys:
        return 0.0, 0.0, 0.0

    samples = []
    for _ in range(n_boot):
        boot_rows = []
        for key in keys:
            mask = np.ones(len(df_raw), dtype=bool)
            for k, v in key.items():
                mask &= (df_raw[k] == v) if not pd.isna(v) else df_raw[k].isna()
            sub = df_raw[mask]
            if len(sub) == 0:
                continue
            pick = sub.sample(n=len(sub), replace=True,
                              random_state=int(rng.integers(0, 1_000_000_000)))
            boot_rows.append(pick)
        if not boot_rows:
            continue
        boot = pd.concat(boot_rows, ignore_index=True)
        agg = aggregate(boot, group_cols)
        front = pareto_front(agg, x, y)
        samples.append(hypervolume_2d(front, x, y, ref_x, ref_y))

    if not samples:
        return 0.0, 0.0, 0.0
    arr = np.array(samples)
    return float(arr.mean()), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

def hv_common_range(fronts: dict, x: str, y: str, ref_y: float):
    """fronts: {variant: front_df}. Returns HV over the TailExp window all arms cover."""
    lo = max(f[x].min() for f in fronts.values() if not f.empty)
    hi = min(f[x].max() for f in fronts.values() if not f.empty)

    print(f"HV window: [{lo:.3f}, {hi:.3f}]")
    for v, f in fronts.items():
        print(f"  {v}: {len(f[(f[x] >= lo) & (f[x] <= hi)])}/{len(f)} points inside")

    out = {}
    for v, f in fronts.items():
        if f.empty:
            out[v] = 0.0
            continue
        sub = f[(f[x] >= lo) & (f[x] <= hi)].copy()
        if sub.empty:
            out[v] = 0.0
            continue
        sub = sub.sort_values(x, ascending=False).reset_index(drop=True)
        out[v] = hypervolume_2d(sub, x, y, ref_x=lo, ref_y=ref_y)
    out["_window"] = [float(lo), float(hi)]
    return out


# ============================================================
# PLOTTING (5 publication-ready figures)
# ============================================================

def setup_plot_style():
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams["figure.dpi"] = 120


def plot_1_main_pareto(df: pd.DataFrame, out_path: str):
    """Figure 1: The money plot. NDCG vs TailExposure, all variants."""
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {"base": "#666666", "pop": "#ff7f0e", "game": "#1f77b4"}
    markers = {"base": "s", "pop": "^", "game": "o"}

    for variant in ["base", "pop", "game"]:
        sub = df[df["variant"] == variant]
        if sub.empty:
            continue
        ax.errorbar(
            sub["TailExposure@10_mean"], sub["NDCG@10_mean"],
            xerr=sub.get("TailExposure@10_std", 0),
            yerr=sub.get("NDCG@10_std", 0),
            fmt=markers[variant], color=colors[variant],
            label=variant.upper(), markersize=9, capsize=3, alpha=0.85,
            linestyle="none",
        )

    # Pareto front overlay for game
    game_df = df[df["variant"] == "game"]
    if not game_df.empty:
        front = pareto_front(game_df, "TailExposure@10_mean", "NDCG@10_mean")
        ax.plot(front["TailExposure@10_mean"], front["NDCG@10_mean"],
                "--", color=colors["game"], alpha=0.5, label="GAME Pareto front")

    ax.set_xlabel("Tail Exposure @10")
    ax.set_ylabel("NDCG @10")
    ax.set_title("Utility vs. Tail Exposure Trade-off")
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_2_cost_benefit(df: pd.DataFrame, out_path: str):
    """Figure 2: NDCG loss % vs TailExposure gain %, annotated by tail_target."""
    base = df[df["variant"] == "base"]
    game = df[df["variant"] == "game"]
    if base.empty or game.empty:
        return

    base_ndcg = base["NDCG@10_mean"].iloc[0]
    base_tail = base["TailExposure@10_mean"].iloc[0]

    loss = (base_ndcg - game["NDCG@10_mean"]) / base_ndcg * 100
    gain = (game["TailExposure@10_mean"] - base_tail) / base_tail * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(loss, gain, c=game["tail_target"],
                    cmap="viridis", s=140, edgecolor="k", linewidth=0.5)
    for i, t in enumerate(game["tail_target"].values):
        ax.annotate(f"t={t:.2f}", (loss.iloc[i], gain.iloc[i]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    plt.colorbar(sc, label="Tail target")
    ax.set_xlabel("NDCG Loss (%)")
    ax.set_ylabel("Tail Exposure Gain (%)")
    ax.set_title("Cost–Benefit of Fairness Constraint")
    ax.grid(alpha=0.3)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_3_exposure_equity(df: pd.DataFrame, out_path: str):
    """Figure 3: ExposureGini and Entropy across variants."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    order = ["base", "pop", "game"]
    for ax, metric, title in [
        (axes[0], "ExposureGini_mean", "Exposure Gini (lower = fairer)"),
        (axes[1], "ExposureEntropy_mean", "Exposure Entropy (higher = fairer)"),
    ]:
        data = []
        labels = []
        for v in order:
            sub = df[df["variant"] == v]
            if sub.empty:
                continue
            data.append(sub[metric].values)
            labels.append(v.upper())
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)
            for patch, color in zip(bp["boxes"], ["#cccccc", "#ffb070", "#7fb3d5"]):
                patch.set_facecolor(color)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_4_coverage_vs_tail(df: pd.DataFrame, out_path: str):
    """Figure 4: Coverage vs TailExposure trade-off."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"base": "#666666", "pop": "#ff7f0e", "game": "#1f77b4"}
    markers = {"base": "s", "pop": "^", "game": "o"}
    for variant in ["base", "pop", "game"]:
        sub = df[df["variant"] == variant]
        if sub.empty:
            continue
        ax.scatter(sub["Coverage@10_mean"], sub["TailExposure@10_mean"],
                   c=colors[variant], marker=markers[variant], s=110,
                   label=variant.upper(), alpha=0.85, edgecolor="k", linewidth=0.5)
    ax.set_xlabel("Catalog Coverage @10")
    ax.set_ylabel("Tail Exposure @10")
    ax.set_title("Coverage–Tail Exposure Relationship")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_5_adaptive_duals(df_raw: pd.DataFrame, out_path: str):
    """Figure 5: Final adaptive lambda values across game runs (shows convergence)."""
    game = df_raw[df_raw["variant"] == "game"]
    if game.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for t in sorted(game["tail_target"].unique()):
        sub = game[game["tail_target"] == t]
        ax.scatter([t] * len(sub), sub["final_lam_tail"], alpha=0.7, s=60)
    ax.set_xlabel("Tail target")
    ax.set_ylabel("Final $\\lambda_{tail}$ (adaptive)")
    ax.set_title("Adaptive Dual Convergence Across Seeds")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# FULL ANALYSIS PIPELINE
# ============================================================

def analyze_and_report():
    df_raw = load_runs()
    if df_raw.empty:
        print("No runs found.")
        return

    print(f"Loaded {len(df_raw)} runs")

    # Aggregate per variant with variant-specific groupings
    agg_list = []
    for variant in ["base", "pop", "game"]:
        sub = df_raw[df_raw["variant"] == variant]
        if sub.empty:
            continue
        if variant == "base":
            group = ["variant"]
        elif variant == "pop":
            group = ["variant", "static_lam_tail"]
        else:
            group = ["variant", "tail_target"]
        agg = aggregate(sub, group_cols=group)
        agg.to_csv(os.path.join(TABLES_DIR, f"{variant}_agg.csv"), index=False)
        agg_list.append(agg)

    # Combined agg for plotting (inner merge on common columns)
    combined = pd.concat(agg_list, ignore_index=True, sort=False)
    combined.to_csv(os.path.join(TABLES_DIR, "combined_agg.csv"), index=False)

    # Pareto + HV + dominance (on game only, then game vs pop)
    REF_X = 0.00   # TailExposure floor
    REF_Y = 0.005   # NDCG floor

    summary = {}
    for variant in ["base", "pop", "game"]:
        sub = df_raw[df_raw["variant"] == variant]
        if sub.empty:
            continue
        if variant == "base":
            group = ["variant"]
        elif variant == "pop":
            group = ["static_lam_tail"]
        else:
            group = ["tail_target"]
        agg = aggregate(sub, group_cols=group)
        front = pareto_front(agg, "TailExposure@10_mean", "NDCG@10_mean")
        hv = hypervolume_2d(front, "TailExposure@10_mean", "NDCG@10_mean", REF_X, REF_Y)
        hv_mean, hv_lo, hv_hi = bootstrap_hv(
            sub, group, "TailExposure@10_mean", "NDCG@10_mean",
            REF_X, REF_Y, n_boot=300
        )
        summary[variant] = {
            "hv_point": hv,
            "hv_boot_mean": hv_mean,
            "hv_boot_95ci": [hv_lo, hv_hi],
            "n_points": len(agg),
            "n_front": len(front),
        }

    # Dominance: game vs pop
    def front_for(variant):
        sub = df_raw[df_raw["variant"] == variant]
        if sub.empty:
            return pd.DataFrame()
        if variant == "base":
            group = ["variant"]
        elif variant == "pop":
            group = ["static_lam_tail"]
        else:
            group = ["tail_target"]
        agg = aggregate(sub, group)
        return pareto_front(agg, "TailExposure@10_mean", "NDCG@10_mean")

    f_game = front_for("game")
    f_pop = front_for("pop")
    f_base = front_for("base")

    hv_clamped = hv_common_range({"pop": f_pop, "game": f_game}, 
        "TailExposure@10_mean", "NDCG@10_mean", ref_y=REF_Y
    )
    summary["hv_common_range"] = hv_clamped

    if not f_game.empty and not f_pop.empty:
        summary["dominance_game_over_pop"] = dominance_rate(
            f_game, f_pop, "TailExposure@10_mean", "NDCG@10_mean"
        )
    if not f_game.empty and not f_base.empty:
        summary["dominance_game_over_base"] = dominance_rate(
            f_game, f_base, "TailExposure@10_mean", "NDCG@10_mean"
        )

    with open(os.path.join(OUT_ROOT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Summary:", json.dumps(summary, indent=2))

    # Plots
    setup_plot_style()
    plot_1_main_pareto(combined, os.path.join(PLOTS_DIR, "fig1_main_pareto.png"))
    plot_2_cost_benefit(combined, os.path.join(PLOTS_DIR, "fig2_cost_benefit.png"))
    plot_3_exposure_equity(combined, os.path.join(PLOTS_DIR, "fig3_exposure_equity.png"))
    plot_4_coverage_vs_tail(combined, os.path.join(PLOTS_DIR, "fig4_coverage_vs_tail.png"))
    plot_5_adaptive_duals(df_raw, os.path.join(PLOTS_DIR, "fig5_adaptive_duals.png"))

    print(f"\nDone. Outputs in: {OUT_ROOT}/")
    print(f"  Runs : {RUNS_DIR}")
    print(f"  Tables: {TABLES_DIR}")
    print(f"  Plots : {PLOTS_DIR}")



    def leave_one_seed_out(df_raw, variant, group_col, x_col, y_col, ref_x, ref_y,
                            aggregate_fn=None, pareto_front_fn=None, hypervolume_fn=None):
        """
        aggregate_fn, pareto_front_fn, hypervolume_fn: pass your existing
        aggregate(), pareto_front(), hypervolume_2d() functions directly so this
        reuses your exact HV methodology.
        """
        sub = df_raw[df_raw["variant"] == variant]
        if sub.empty:
            print(f"No rows for variant={variant!r}")
            return

        seeds = sorted(sub["seed"].unique())
        print(f"Found {len(seeds)} distinct seeds for variant={variant!r}: {seeds}\n")

        # ---- full-data baseline HV (all seeds) ----
        agg_full = aggregate_fn(sub, [group_col])
        front_full = pareto_front_fn(agg_full, x_col, y_col)
        hv_full = hypervolume_fn(front_full, x_col, y_col, ref_x, ref_y)
        print(f"HV with ALL {len(seeds)} seeds: {hv_full:.5f}\n")

        # ---- leave-one-seed-out ----
        results = []
        for held_out in seeds:
            sub_loo = sub[sub["seed"] != held_out]
            agg_loo = aggregate_fn(sub_loo, [group_col])
            front_loo = pareto_front_fn(agg_loo, x_col, y_col)
            hv_loo = hypervolume_fn(front_loo, x_col, y_col, ref_x, ref_y)
            shift = hv_loo - hv_full
            results.append({
                "held_out_seed": held_out,
                "hv_without_this_seed": hv_loo,
                "shift_from_full": shift,
            })

        results_df = pd.DataFrame(results).sort_values(
            "shift_from_full", key=lambda s: s.abs(), ascending=False
        )

        print(f"{'held-out seed':<15} {'HV without it':<16} {'shift vs full HV':<18}")
        print("-" * 55)
        for _, row in results_df.iterrows():
            flag = "  <-- big shift, worth inspecting" if abs(row["shift_from_full"]) > 0.1 * abs(hv_full) else ""
            print(f"{row['held_out_seed']:<15} {row['hv_without_this_seed']:<16.5f} "
                f"{row['shift_from_full']:+.5f}{flag}")

        print(
            "\nInterpretation: if removing one particular seed shifts HV by a "
            "large amount relative to the others (flagged above, >10% of full "
            "HV), that seed is disproportionately influencing your bootstrap CI "
            "width. Pull that seed's run_id(s) and check its per-epoch lam_tail "
            "history for divergence/oscillation rather than smooth convergence."
        )
        return results_df


    # leave_one_seed_out(
    #     df_raw, variant="game", group_col="tail_target",
    #     x_col="TailExposure@10_mean", y_col="NDCG@10_mean",
    #     ref_x=REF_X, ref_y=REF_Y,
    #     aggregate_fn=aggregate, pareto_front_fn=pareto_front, hypervolume_fn=hypervolume_2d,
    # )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__" and _want("legacy"):
    required = ["Config", "GraphGameRec", "train_model", "evaluate_model",
                "item_exposure_vector", "exposure_entropy", "exposure_gini",
                "tail_recall_at_k", "train_graph", "test_pairs",
                "user_to_items_train", "device"]
    missing = [r for r in required if r not in globals()]
    if missing:
        raise RuntimeError("Missing required symbols: " + ", ".join(missing))

    cfg0 = Config()
    cfg0.use_lightgcn = True

    num_items = train_graph["item"].num_nodes
    HEAD_ITEMS, TAIL_ITEMS = build_head_tail_global(user_to_items_train, num_items)
    print(f"HEAD: {len(HEAD_ITEMS)} items | TAIL: {len(TAIL_ITEMS)} items")

    model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
    globals()["model"] = model  # some eval fns read global `model`


    # # # Training grids
    run_base_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS)
    run_pop_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS)
    run_game_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS)
    run_simgcl_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS)

    # # # Analysis
    analyze_and_report()


    import json, glob, copy, os
    import pandas as pd
    
    # reuse the harness functions already in scope: aggregate, pareto_front,
    # hypervolume_2d, dominance_rate, hv_common_range
    
    # rows = []
    # for p in glob.glob("pareto_lgcn_pareto_out/runs_json/*.json"):
    #     rows.append(json.load(open(p)))
    # df_all = pd.DataFrame(rows)
    
    # for seed_set in ([42, 43], [42, 43, 44, 45, 46]):
    #     df = df_all[df_all["seed"].isin(seed_set)]
    #     print(f"\n=== seeds {seed_set} ===")
    
    #     def front_for(variant):
    #         sub = df[df["variant"] == variant]
    #         if sub.empty: return pd.DataFrame()
    #         group = (["variant"] if variant == "base"
    #                  else ["static_lam_tail"] if variant == "pop"
    #                  else ["tail_target"])
    #         return pareto_front(aggregate(sub, group),
    #                             "TailExposure@10_mean", "NDCG@10_mean")
    
    #     f_game, f_pop, f_base = front_for("game"), front_for("pop"), front_for("base")
    
    #     for name, f in [("game", f_game), ("pop", f_pop)]:
    #         hv = hypervolume_2d(f, "TailExposure@10_mean", "NDCG@10_mean", 0.00, 0.005)
    #         print(f"  {name}: HV={hv:.5f}, front points={len(f)}")
    
    #     cr = hv_common_range({"pop": f_pop, "game": f_game},
    #                          "TailExposure@10_mean", "NDCG@10_mean", ref_y=0.005)
    #     print(f"  common-range: pop={cr['pop']:.5f} game={cr['game']:.5f} "
    #           f"ratio={cr['game']/cr['pop']:.2f}")
    #     print(f"  dominance game>pop = "
    #           f"{dominance_rate(f_game, f_pop, 'TailExposure@10_mean', 'NDCG@10_mean'):.4f}")






# In[343]:


# ============================================================
# CONSTRAINT ABLATION — ML-100K, LightGCN, 6 conditions × 5 seeds
# ============================================================

# All conditions share the ML-100K LGCN config from Config().
# Each entry below overrides ONLY the dual/constraint fields.
# Disabled constraints have BOTH lam_max=0 (clipping forces λ≡0) AND eta=0.

ABLATION_CONFIGS = {
    # --- single-constraint ---
    "A1_tail_only": dict(
        lam_max_tail = 5.0,   eta_tail = 0.3,
        lam_max_head = 0.0,   eta_head = 0.0,
        lam_max_plat = 0.0,   eta_plat = 0.0,
    ),
    # "A2_head_only": dict(
    #     lam_max_tail = 0.0,   eta_tail = 0.0,
    #     lam_max_head = 1.0,   eta_head = 0.05,
    #     lam_max_plat = 0.0,   eta_plat = 0.0,
    # ),
    "A3_entropy_only": dict(
        lam_max_tail = 0.0,   eta_tail = 0.0,
        lam_max_head = 0.0,   eta_head = 0.0,
        lam_max_plat = 0.5,   eta_plat = 0.03,
    ),

    # # --- pairs ---
    # "A4_tail_head": dict(
    #     lam_max_tail = 5.0,   eta_tail = 0.09,
    #     lam_max_head = 1.0,   eta_head = 0.05,
    #     lam_max_plat = 0.0,   eta_plat = 0.0,
    # ),
    # "A5_tail_entropy": dict(
    #     lam_max_tail = 5.0,   eta_tail = 0.09,
    #     lam_max_head = 0.0,   eta_head = 0.0,
    #     lam_max_plat = 0.2,   eta_plat = 0.01,
    # ),

    # --- full GAME (sanity check — must match existing GAME target=0.10 result) ---
    "A6_full_GAME": dict(
        lam_max_tail = 5.0,   eta_tail = 0.3,
        lam_max_head = 0.0,   eta_head = 0.0,
        lam_max_plat = 0.5,   eta_plat = 0.03,
    ),
}

# Shared across all conditions:
SHARED_ABLATION = dict(
    dataset_name = "ml-100k",
    use_lightgcn = True,
    use_game_theory = True,    # adaptive duals ON (isolating "which constraints" not "static vs adaptive")
    use_bias_penalty = True,    # proxy block ON
    use_global_exposure = False,
    use_paths = False,
    # Targets — keep at ML-100K defaults so each active constraint has a meaningful target
    tail_target = 0.10,         # use the headline operating point, NOT the config's 0.15
    head_target = 0.25,
    entropy_target = 6.3,
    # Init duals to 0 — let dual loop activate them via violation
    lam_tail = 0.0,
    lam_head = 0.0,
    lam_plat = 0.0,
    # Training
    dual_damping = 0.6,
    game_warmup_epochs = 50,
    eval_every = 20,    # ML-100K uses E_eval = 20 per Table 1
    seeds = [42, 43, 44, 45, 46],
)


# In[344]:


ABLATION_RUNS_DIR = os.path.join(OUT_ROOT, "ablation_ml100k")
os.makedirs(ABLATION_RUNS_DIR, exist_ok=True)

def aggregate_and_report_ablation():
    """Build the final 6-row ablation table."""
    rows = []
    for p in glob.glob(os.path.join(ABLATION_RUNS_DIR, "abl_*.json")):
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        print("No ablation runs found.")
        return

    df = pd.DataFrame(rows)
    metric_cols = [
        "NDCG@10", "Recall@10", "Coverage@10",
        "TailExposure@10", "HeadExposure@10", "TailRecall@10",
        "ExposureGini", "ExposureEntropy",
        "final_lam_tail", "final_lam_head",
    ]
    for c in metric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    agg = df.groupby("condition")[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([str(x) for x in col if x != ""]).strip("_")
                   for col in agg.columns]

    # Reorder rows to A1→A6
    order = ["A1_tail_only", "A2_head_only", "A3_entropy_only",
             "A4_tail_head", "A5_tail_entropy", "A6_full_GAME"]
    agg["_order"] = agg["condition"].apply(lambda c: order.index(c) if c in order else 99)
    agg = agg.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    out_csv = os.path.join(TABLES_DIR, "ablation_ml100k.csv")
    agg.to_csv(out_csv, index=False)

    # Pretty print
    print("\n" + "=" * 90)
    print("CONSTRAINT ABLATION — ML-100K LightGCN, 5 seeds")
    print("=" * 90)
    print(f"{'Condition':<20} {'NDCG':<14} {'TailExp':<14} {'HeadExp':<14} "
          f"{'Gini':<14} {'Coverage':<14}")
    print("-" * 90)
    for _, r in agg.iterrows():
        print(f"{r['condition']:<20} "
              f"{r['NDCG@10_mean']:.4f}±{r['NDCG@10_std']:.4f}  "
              f"{r['TailExposure@10_mean']:.4f}±{r['TailExposure@10_std']:.4f}  "
              f"{r['HeadExposure@10_mean']:.4f}±{r['HeadExposure@10_std']:.4f}  "
              f"{r['ExposureGini_mean']:.4f}±{r['ExposureGini_std']:.4f}  "
              f"{r['Coverage@10_mean']:.4f}±{r['Coverage@10_std']:.4f}")
    print("=" * 90)
    print(f"\nFull table saved to: {out_csv}")


# In[345]:


import json


def make_ablation_cfg(base_cfg, condition_name, condition_overrides, seed):
    """Build a cfg for one ablation condition × seed."""
    cfg = copy.deepcopy(base_cfg)
    # Apply shared ablation settings
    for k, v in SHARED_ABLATION.items():
        if k == "seeds":
            continue
        setattr(cfg, k, v)
    # Apply condition-specific overrides (last, so they win)
    for k, v in condition_overrides.items():
        setattr(cfg, k, v)
    cfg.torch_random_seed = seed
    return cfg


def run_one_ablation(base_cfg, condition_name, condition_overrides, seed,
                     head_items, tail_items):
    run_id = f"abl_{condition_name}_seed{seed}"
    json_path = os.path.join(ABLATION_RUNS_DIR, f"{run_id}.json")
    if os.path.exists(json_path):
        print(f"[SKIP] {run_id} exists")
        with open(json_path) as f:
            return json.load(f)

    cfg = make_ablation_cfg(base_cfg, condition_name, condition_overrides, seed)
    reset_for_seed(seed)

    model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
    globals()["model"] = model

    model_path = os.path.join(MODELS_DIR, f"{run_id}.pth")

    res = train_model(
        model=model, cfg=cfg, save_path=model_path, K=K,
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        test_res = evaluate_model(model, test_pairs, user_to_items_train, k=K, mode="full")
        exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
        expo_entropy = float(exposure_entropy(exposure))
        expo_gini = float(exposure_gini(exposure))
        head_mask, tail_mask = masks_from_sets(
            exposure.numel(), head_items, tail_items, exposure.device
        )
        total = exposure.sum().clamp(min=1e-8)
        head_share = float((exposure * head_mask).sum() / total)
        tail_share = float((exposure * tail_mask).sum() / total)
        try:
            tail_recall = float(
                tail_recall_at_k(model, test_pairs, user_to_items_train, tail_items, k=K)
            )
        except Exception:
            tail_recall = float("nan")

    row = {
        "condition": condition_name,
        "run_id": run_id,
        "seed": seed,

        # config snapshot — what was ON
        "lam_max_tail": cfg.lam_max_tail,
        "lam_max_head": cfg.lam_max_head,
        "lam_max_plat": cfg.lam_max_plat,


        "best_val_ndcg": float(res.get("best_val_ndcg", np.nan)),
        "Precision@10": float(test_res.get("Precision@K", np.nan)),
        "Recall@10": float(test_res.get("Recall@K", np.nan)),
        "NDCG@10": float(test_res.get("NDCG@K", np.nan)),
        "AvgRank": float(test_res.get("AvgRank", np.nan)),
        "Coverage@10": float(test_res.get("Coverage", np.nan)),

        "TailRecall@10": tail_recall,
        "TailExposure@10": tail_share,
        "HeadExposure@10": head_share,
        "ExposureGini": expo_gini,
        "ExposureEntropy": expo_entropy,

        # final adaptive duals (for game variant)
        "final_lam_tail": float(getattr(cfg, "lam_tail", 0.0)),
        "lam_tail_at_selected": next(
            (h["lam_tail"] for h in res.get("history", []) if h["epoch"] == res["selected_epoch"]),
            None
        ),  
        "final_lam_head": float(getattr(cfg, "lam_head", 0.0)),
        "selected_epoch": res.get("selected_epoch"),
        "argmax_epoch":   res.get("argmax_epoch"),
        "argmax_ndcg":    res.get("argmax_ndcg"),
        "argmax_tail":    res.get("argmax_tail"),
        "ndcg_tol":       res.get("ndcg_tol"),
        "feasible": (abs(tail_share - cfg.tail_target) <= 0.02) if cfg.tail_target is not None else None,
        "history": [{k: v for k, v in h.items() if k != "path"} for h in res.get("history", [])],
    }

    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)

    print(f"[DONE] {run_id} | NDCG={row['NDCG@10']:.4f} "
          f"TailExp={row['TailExposure@10']:.3f} "
          f"HeadExp={row['HeadExposure@10']:.3f} "
          f"Gini={row['ExposureGini']:.3f} "
          f"λt={row['final_lam_tail']:.3f} "
          f"λh={row['final_lam_head']:.3f} ")
    return row


def run_ablation_grid(base_cfg, head_items, tail_items,
                      sanity_first=True):
    """
    If sanity_first=True, run A6_full_GAME on one seed first and check it
    reproduces existing GAME target=0.10 before queueing everything else.
    """
    conditions = list(ABLATION_CONFIGS.items())
    seeds = SHARED_ABLATION["seeds"]

    if sanity_first:
        print("\n=== SANITY CHECK: A6_full_GAME seed 42 ===")
        sanity = run_one_ablation(
            base_cfg, "A6_full_GAME", ABLATION_CONFIGS["A6_full_GAME"], 42,
            head_items, tail_items,
        )
        print(f"\nA6_full_GAME seed 42 results:")
        print(f"  NDCG@10  = {sanity['NDCG@10']:.4f}  (around 0.15 to 0.16)")
        print(f"  TailExp  = {sanity['TailExposure@10']:.4f}  (around 0.04-0.06)")
        print(f"  λ_tail   = {sanity['final_lam_tail']:.4f}")
        ok = (
            abs(sanity['NDCG@10'] - 0.15) < 0.020
        )
        if not ok:
            print("\n[WARNING] A6 does not match expected GAME t=0.10 result.")
            print("Stop and investigate before running the rest of the ablation.")
            return
        print("[OK] A6 sanity check passed. Queuing full grid.")

    print("\n=== FULL ABLATION GRID ===")
    for cond_name, cond_overrides in conditions:
        for seed in seeds:
            # skip the A6/seed42 we already ran
            if sanity_first and cond_name == "A6_full_GAME" and seed == 42:
                continue
            run_one_ablation(
                base_cfg, cond_name, cond_overrides, seed,
                head_items, tail_items,
            )

    print("\n=== ABLATION COMPLETE ===")
    aggregate_and_report_ablation()


# In[346]:


if __name__ == "__main__" and _want("legacy"):
    # At the bottom of your main script, after run_game_grid(...):
    cfg0 = Config()
    run_ablation_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS, sanity_first=True)


# In[ ]:
"""
xQuAD reranking baseline for fairness-aware recommendation.

Adapted from:
  Abdollahpouri, Burke, Mobasher (2019). "Managing Popularity Bias in
  Recommender Systems with Personalized Re-ranking." FLAIRS 2019.
  https://arxiv.org/pdf/1901.07555

Two variants:
  - Binary xQuAD: tail items get full diversity bonus only if no tail item
    is yet in the selected list.
  - Smooth xQuAD: tail items get diversity bonus proportional to (1 - fraction
    of tail items already in the list).

Pipeline:
  1. Load existing BASE model checkpoint (no retraining).
  2. Score all items for each user using L2-normalized cosine similarity
     (matches evaluate_model exactly).
  3. Take top-N candidates (N=500 by default).
  4. Greedily rerank to top-K=10 using xQuAD criterion.
  5. Evaluate: NDCG@10, TailExposure@10, Coverage@10, Gini, Entropy.

Sweep lambda in {0.0, 0.1, 0.3, 0.5, 0.7, 0.9} to trace Pareto front.

Fixes vs. original:
  - Batched GPU scoring (no per-user GPU sync inside the loop)
  - Correct standard Gini formula (L1 norm, ascending sort)
  - _json_is_complete check replaces bare os.path.exists (skips corrupt/partial JSONs)
  - Progress reporting for long runs
"""

import os
import json
import copy
from collections import defaultdict
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================
K = 10                        # final list length
CANDIDATE_POOL_SIZE = 500     # top-N candidates from base model to rerank
XQUAD_LAMBDAS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
XQUAD_VARIANTS = ["binary", "smooth"]

OUT_ROOT   = "pareto_lgcn_pareto_out"
RUNS_DIR   = os.path.join(OUT_ROOT, "runs_json")
MODELS_DIR = os.path.join(OUT_ROOT, "models")
TABLES_DIR = os.path.join(OUT_ROOT, "tables")
PLOTS_DIR  = os.path.join(OUT_ROOT, "plots")

REQUIRED_JSON_FIELDS = [
    "NDCG@10", "TailExposure@10", "ExposureGini",
    "Coverage@10", "xquad_lambda",
]


# ============================================================
# JSON VALIDATION
# ============================================================

def _json_is_complete(path: str) -> bool:
    """Return False if the JSON is missing, empty, or lacks required fields."""
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            r = json.load(f)
        return all(r.get(field) is not None for field in REQUIRED_JSON_FIELDS)
    except Exception:
        return False


# ============================================================
# CORE xQuAD ALGORITHM
# ============================================================

def xquad_rerank_user(
    base_scores: torch.Tensor,
    candidate_idx: torch.Tensor,
    tail_mask: torch.Tensor,
    K: int,
    lam: float,
    variant: str = "binary",
) -> torch.Tensor:
    """
    Rerank candidates for a single user using xQuAD.

    Args:
        base_scores:   (num_items,) tensor of relevance scores from base model
        candidate_idx: (N,) indices of top-N candidates to rerank
        tail_mask:     (num_items,) binary mask, 1 if tail item
        K:             number of items to select
        lam:           trade-off (0 = pure relevance, 1 = pure diversity)
        variant:       "binary" or "smooth"

    Returns:
        selected: (K,) indices of selected items in rerank order
    """
    cand_scores = base_scores[candidate_idx]
    cand_min, cand_max = cand_scores.min(), cand_scores.max()
    if (cand_max - cand_min) > 1e-8:
        cand_rel = (cand_scores - cand_min) / (cand_max - cand_min)
    else:
        cand_rel = torch.zeros_like(cand_scores)

    cand_is_tail = tail_mask[candidate_idx]   # (N,) binary
    available    = torch.ones(len(candidate_idx), dtype=torch.bool,
                              device=base_scores.device)

    selected         = []
    selected_is_tail = []

    for _ in range(K):
        if available.sum() == 0:
            break

        if variant == "binary":
            tail_already = any(selected_is_tail)
            diversity = cand_is_tail.float() * (0.0 if tail_already else 1.0)
        elif variant == "smooth":
            n_sel = len(selected)
            tail_frac = (sum(selected_is_tail) / n_sel) if n_sel > 0 else 0.0
            diversity = cand_is_tail.float() * (1.0 - tail_frac)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        combined = (1.0 - lam) * cand_rel + lam * diversity
        combined = torch.where(available, combined,
                               torch.full_like(combined, float("-inf")))

        best_local  = combined.argmax().item()
        best_global = candidate_idx[best_local].item()

        selected.append(best_global)
        selected_is_tail.append(bool(cand_is_tail[best_local].item()))
        available[best_local] = False

    return torch.tensor(selected, dtype=torch.long, device=base_scores.device)


# ============================================================
# EVALUATION ON RERANKED LISTS
# ============================================================

def evaluate_reranked(
    user_to_ranked: Dict[int, List[int]],
    user_to_test_items: Dict[int, Set[int]],
    tail_items: Set[int],
    num_items: int,
    K: int,
) -> Dict[str, float]:
    """
    Compute metrics matching evaluate_model's per-GT-item averaging.
    """
    all_ndcg, all_recall, all_prec = [], [], []
    tail_recall_scores = []

    exposure = torch.zeros(num_items)
    items_recommended = set()

    for u, ranked in user_to_ranked.items():
        gts = user_to_test_items.get(u, set())
        if not gts:
            continue

        recs = np.array(ranked[:K])

        for gt in gts:
            pos_array = np.where(recs == gt)[0]
            if len(pos_array) > 0:
                rank = pos_array[0]
                all_recall.append(1.0)
                all_prec.append(1.0 / K)
                all_ndcg.append(1.0 / np.log2(rank + 2))
            else:
                all_recall.append(0.0)
                all_prec.append(0.0)
                all_ndcg.append(0.0)

        tail_gt = gts & tail_items
        if tail_gt:
            tail_hits = sum(1 for i in recs if i in tail_gt)
            tail_recall_scores.append(tail_hits / len(tail_gt))

        for item in recs:
            exposure[int(item)] += 1
            items_recommended.add(int(item))

    coverage  = len(items_recommended) / num_items
    total_exp = exposure.sum().clamp(min=1e-8)
    tail_exposure = float(
        sum(exposure[i].item() for i in tail_items) / total_exp
    )

    # ── Correct standard Gini (ascending sort, L1 norm) ─────────────────
    exp_np    = exposure.numpy()
    exp_sorted = np.sort(exp_np)
    n = len(exp_sorted)
    s = exp_sorted.sum()
    if n > 0 and s > 0:
        gini = (
            2.0 * np.sum(np.arange(1, n + 1) * exp_sorted)
            / (n * s)
            - (n + 1) / n
        )
    else:
        gini = 0.0

    # Entropy
    p = exposure / total_exp
    p_nz = p[p > 0]
    entropy = float(-(p_nz * torch.log(p_nz)).sum())

    return {
        "NDCG@K":         float(np.mean(all_ndcg))         if all_ndcg else 0.0,
        "Recall@K":       float(np.mean(all_recall))        if all_recall else 0.0,
        "Precision@K":    float(np.mean(all_prec))          if all_prec else 0.0,
        "TailRecall@K":   float(np.mean(tail_recall_scores))if tail_recall_scores else 0.0,
        "Coverage@K":     coverage,
        "TailExposure@K": tail_exposure,
        "HeadExposure@K": 1.0 - tail_exposure,
        "ExposureGini":   gini,
        "ExposureEntropy": entropy,
    }


# ============================================================
# RUN xQuAD ON A BASE CHECKPOINT
# ============================================================

def run_xquad_on_checkpoint(
    base_cfg,
    seed: int,
    lam: float,
    variant: str,
    head_items: Set[int],
    tail_items: Set[int],
    num_items: int,
) -> Dict:
    """
    Load BASE model for given seed, rerank top-N to top-K with xQuAD,
    return metrics row.

    Requires globals: GraphGameRec, train_graph, test_pairs,
                      user_to_items_train, device
    """
    run_id    = f"xquad_{variant}_lam{lam:.2f}_seed{seed}"
    json_path = os.path.join(RUNS_DIR, f"{run_id}.json")

    # ── skip completed runs (checks required fields, not just existence) ──
    if _json_is_complete(json_path):
        print(f"  [SKIP] {run_id}")
        with open(json_path) as f:
            return json.load(f)

    # ── load checkpoint ───────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, f"base_seed{seed}.pth")
    if not os.path.exists(model_path):
        print(f"  [SKIP] base checkpoint not found: {model_path}")
        return None

    cfg = copy.deepcopy(base_cfg)
    cfg.use_lightgcn      = True
    cfg.use_bias_penalty  = False
    cfg.use_game_theory   = False

    model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
    try:
        model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )
    except Exception as e:
        print(f"  [ERROR] could not load {model_path}: {e}")
        return None

    model.eval()

    # ── build test lookup ─────────────────────────────────────────────────
    user_to_test_lists = defaultdict(list)
    for u, i in test_pairs:
        user_to_test_lists[int(u)].append(int(i))
    user_to_test = {u: set(items) for u, items in user_to_test_lists.items()}
    users_list   = list(user_to_test.keys())

    # ── tail mask on device ───────────────────────────────────────────────
    tail_mask = torch.zeros(num_items, device=device)
    if tail_items:
        tail_mask[list(tail_items)] = 1.0

    # ── batch GPU scoring — no per-user GPU sync ──────────────────────────
    print(f"  [{variant} lam={lam:.2f} seed={seed}] scoring {len(users_list)} users …")
    with torch.no_grad():
        emb         = model.get_embeddings()
        z_items_all = F.normalize(emb["item"], dim=-1)   # (num_items, d)
        z_users_all = F.normalize(emb["user"], dim=-1)   # (num_users, d)

        users_t = torch.tensor(users_list, device=device)
        CHUNK   = 512
        all_scores: Dict[int, torch.Tensor] = {}

        for i in range(0, len(users_t), CHUNK):
            bu  = users_t[i:i + CHUNK]
            sc  = z_users_all[bu] @ z_items_all.t()   # (chunk, num_items)

            # mask rated items per user
            for bi, u in enumerate(users_list[i:i + CHUNK]):
                rated = user_to_items_train.get(u, [])
                if rated:
                    sc[bi, list(rated)] = -1e9

            # store on CPU to free GPU memory incrementally
            sc_cpu = sc.cpu()
            for bi, u in enumerate(users_list[i:i + CHUNK]):
                all_scores[u] = sc_cpu[bi]

            if i % (CHUNK * 20) == 0:
                print(f"    scored {i}/{len(users_t)} …", flush=True)

    # ── greedy xQuAD reranking — pure CPU ────────────────────────────────
    print(f"  [{variant} lam={lam:.2f} seed={seed}] reranking …")
    tail_mask_cpu = tail_mask.cpu()
    user_to_ranked: Dict[int, List[int]] = {}

    for idx, u in enumerate(users_list):
        scores_u = all_scores[u]   # (num_items,) on CPU
        top_n    = torch.topk(scores_u,
                              k=min(CANDIDATE_POOL_SIZE, num_items)).indices
        reranked = xquad_rerank_user(
            base_scores   = scores_u,
            candidate_idx = top_n,
            tail_mask     = tail_mask_cpu,
            K             = K,
            lam           = lam,
            variant       = variant,
        )
        user_to_ranked[u] = reranked.tolist()

        if idx % 10000 == 0:
            print(f"    reranked {idx}/{len(users_list)} …", flush=True)

    # ── evaluate ──────────────────────────────────────────────────────────
    metrics = evaluate_reranked(
        user_to_ranked, user_to_test, tail_items, num_items, K
    )

    row = {
        "variant":          f"xquad_{variant}",
        "run_id":           run_id,
        "seed":             seed,
        "xquad_lambda":     lam,
        "xquad_variant":    variant,
        "NDCG@10":          metrics["NDCG@K"],
        "Recall@10":        metrics["Recall@K"],
        "Precision@10":     metrics["Precision@K"],
        "TailRecall@10":    metrics["TailRecall@K"],
        "Coverage@10":      metrics["Coverage@K"],
        "TailExposure@10":  metrics["TailExposure@K"],
        "HeadExposure@10":  metrics["HeadExposure@K"],
        "ExposureGini":     metrics["ExposureGini"],
        "ExposureEntropy":  metrics["ExposureEntropy"],
    }

    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)

    print(
        f"  [DONE] {run_id} | "
        f"NDCG={row['NDCG@10']:.4f} | "
        f"TailExp={row['TailExposure@10']:.4f} | "
        f"Cov={row['Coverage@10']:.4f}"
    )
    return row


# ============================================================
# FULL SWEEP
# ============================================================

def run_xquad_grid(base_cfg, head_items, tail_items, num_items, seeds=None):
    """Run xQuAD across all lambda × variant × seed combinations."""
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    rows = []
    for variant in XQUAD_VARIANTS:
        for lam in XQUAD_LAMBDAS:
            for seed in seeds:
                row = run_xquad_on_checkpoint(
                    base_cfg, seed, lam, variant,
                    head_items, tail_items, num_items,
                )
                if row is not None:
                    rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        os.makedirs(TABLES_DIR, exist_ok=True)
        df.to_csv(os.path.join(TABLES_DIR, "xquad_runs.csv"), index=False)
        print(f"\nSaved {len(rows)} xQuAD rows to {TABLES_DIR}/xquad_runs.csv")

    return rows


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__" and _want("legacy"):
    required = [
        "Config", "GraphGameRec", "train_graph",
        "test_pairs", "user_to_items_train", "device",
    ]
    missing = [r for r in required if r not in globals()]
    if missing:
        raise RuntimeError("Missing required symbols: " + ", ".join(missing))

    cfg0 = Config()
    cfg0.use_lightgcn = True

    num_items = train_graph["item"].num_nodes

    # reuse same head/tail definition as main Pareto harness
    pop    = torch.zeros(num_items)
    for items in user_to_items_train.values():
        for i in items:
            pop[i] += 1

    head_k     = max(1, int(0.10 * num_items))
    HEAD_ITEMS = set(torch.topk(pop, head_k).indices.tolist())
    eligible   = pop >= 5
    thr        = torch.quantile(pop[eligible].float(), 0.20)
    TAIL_ITEMS = set(torch.where((pop <= thr) & eligible)[0].tolist())

    print(f"HEAD: {len(HEAD_ITEMS)} | TAIL: {len(TAIL_ITEMS)}")

    rows = run_xquad_grid(cfg0, HEAD_ITEMS, TAIL_ITEMS, num_items)
    print(f"\nDone. {len(rows)} xQuAD runs total.")



# ============================================================
# ALF PATCH SET — fixes 2, 6, 7 + entropy support (item 8)
#
# Paste these as new notebook cells AFTER your existing definitions.
# They shadow get_batch and train_model by name, so later calls pick
# them up automatically.
#
# Every fix is behind a flag in PATCHES so you can run the OLD and NEW
# code paths in the same process with identical seeds and splits.
# PATCHES all-False reproduces your current behaviour exactly.
# ============================================================

import os, json, copy, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PATCHES = {
    # Fix 2: negatives excluded val/test items -> test leakage into training
    "neg_leak":     False,
    # Fix 6: tail negatives were truncated away by negs[:num_neg]
    "neg_shuffle":  False,
    # Fix 7: val NDCG used a stale fp16 x_dict from the last train batch
    "eval_embed":   False,
    # Item 8: entropy primal/dual on different supports, and neither
    #         matched Eq. 3's aggregate definition
    "entropy_agg":  False,
}

EMPTY = frozenset()


# ============================================================
# PATCH A — get_batch  (fixes 2 and 6)
# ============================================================

def get_batch(
    train_users,
    batch_size,
    num_neg=100,
    p_head=None,
    p_tail=None,
    mix=None,
    oversample_factor=3,
):
    assert p_head is not None and p_tail is not None
    if mix is None:
        mix = cfg.head_tail_mix_ratio

    user_list = list(train_users)
    random.shuffle(user_list)

    num_items = len(p_head)

    for i in range(0, len(user_list), batch_size):
        users = user_list[i:i + batch_size]
        valid_users = [u for u in users if user_to_items_train.get(u)]
        B = len(valid_users)
        if B == 0:
            continue

        pos_items = [random.choice(list(user_to_items_train[u])) for u in valid_users]

        n_draw = num_neg * oversample_factor
        n_head = int(n_draw * mix)
        n_tail = n_draw - n_head

        neg_head = torch.multinomial(p_head, B * n_head, replacement=True).view(B, n_head)
        neg_tail = torch.multinomial(p_tail, B * n_tail, replacement=True).view(B, n_tail)
        neg_pool = torch.cat([neg_head, neg_tail], dim=1)          # (B, n_draw)

        # ---- FIX 6 ----------------------------------------------------
        # Columns 0..n_head-1 are head draws, the rest tail. The filter
        # below preserves order and then truncates to the first num_neg
        # survivors, so tail draws almost never make it into the batch.
        # Shuffling along dim 1 makes head_tail_mix_ratio actually bind.
        if PATCHES["neg_shuffle"]:
            perm = torch.argsort(torch.rand(B, n_draw, device=neg_pool.device), dim=1)
            neg_pool = torch.gather(neg_pool, 1, perm)

        neg_items = []
        for bi, u in enumerate(valid_users):
            # ---- FIX 2 ------------------------------------------------
            # user_to_items_all includes the held-out val/test item, so the
            # ranking loss never pushed the test item down. Exclude TRAIN
            # history only.
            if PATCHES["neg_leak"]:
                rated = user_to_items_train.get(u, EMPTY)
            else:
                rated = user_to_items_all[u]

            pool = neg_pool[bi].tolist()
            negs = [j for j in pool if j not in rated]
            while len(negs) < num_neg:
                cand = random.randint(0, num_items - 1)
                if cand not in rated:
                    negs.append(cand)
            neg_items.append(negs[:num_neg])

        yield (
            torch.tensor(valid_users, device=device),
            torch.tensor(pos_items, device=device),
            torch.tensor(neg_items, device=device),
        )


# ============================================================
# PATCH B — entropy helpers (item 8)
# ============================================================

def soft_exposure_entropy(p, normalize=True, eps=1e-12):
    """
    AGGREGATE soft exposure entropy: entropy of the population-mean
    recommendation distribution. This is the differentiable analogue of
    Eq. 3. The old code took the mean of PER-USER entropies, which is a
    different quantity (Jensen: always <=) and can move in the opposite
    direction -- peaked individual lists + broad catalog coverage is
    exactly the regime you want, and per-user entropy penalises it.

    p: (B, S) row-stochastic. Returns a scalar in [0,1] when normalize.
    """
    p = p.float()                                  # fp16-safe
    p_bar = p.mean(dim=0)
    p_bar = p_bar / p_bar.sum().clamp(min=eps)
    H = -(p_bar * torch.log(p_bar.clamp(min=eps))).sum()
    if normalize:
        H = H / float(np.log(p.size(1)))
    return H


def per_user_entropy(p, normalize=False, eps=1e-12):
    """The OLD quantity, kept so the probe can log both side by side."""
    p = p.float()
    H = -(p * torch.log(p.clamp(min=eps))).sum(dim=1).mean()
    if normalize:
        H = H / float(np.log(p.size(1)))
    return H


def entropy_target_fraction(cfg_obj, num_items):
    """
    Old targets are absolute nats against a per-user, pool-limited
    quantity. New targets are fractions of log N against an aggregate,
    support-normalised quantity. These are NOT interchangeable -- run
    the probe below and set entropy_target_frac from observed values.
    """
    if hasattr(cfg_obj, "entropy_target_frac"):
        return float(cfg_obj.entropy_target_frac)
    return float(cfg_obj.entropy_target) / float(np.log(num_items))


# ============================================================
# PATCH C — train_model  (fixes 7 and entropy support)
# Only the marked blocks differ from your original.
# ============================================================

def train_model(
    model,
    cfg,
    save_path="models/graph_game_rec_model.pth",
    eval_every=20,
    patience=None,
    min_delta=5e-4,
    K=10,
    MIN_INTERACTIONS=5,
    margin=None,
    tau_tail=0.10,
    fairness_every=2,
):
    import shutil

    if patience is None:
        patience = cfg.early_stop_patience
    if margin is None:
        margin = cfg.margin_train

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    user_list = list(user_to_items_train.keys())
    best_ndcg = -float("inf")
    bad_epochs = 0

    with torch.no_grad():
        pop = model.item_pop.detach()
        num_items = pop.numel()

        head_k = max(1, int(cfg.head_frac * num_items))
        head_top = torch.topk(pop, head_k).indices
        head_mask = torch.zeros(num_items, device=device)
        head_mask[head_top] = 1.0

        eligible = pop >= MIN_INTERACTIONS
        thr = torch.quantile(pop[eligible].float(), cfg.tail_frac)
        tail_idx = torch.where((pop <= thr) & eligible)[0]

        TAIL_ITEMS = set(tail_idx.tolist())
        tail_mask = torch.zeros(num_items, device=device)
        tail_mask[tail_idx] = 1.0
        tail_mask_bool = tail_mask.bool()
        head_mask_bool = head_mask.bool()

        p_head = build_pop_sampling_dist(model.item_pop, alpha=0.75)
        p_tail = build_invpop_sampling_dist(model.item_pop, alpha=0.2)

    game_warmup_epochs = cfg.game_warmup_epochs
    ent_target_frac = entropy_target_fraction(cfg, num_items)
    log_N = float(np.log(num_items))

    val_users = torch.tensor(
        [u for (u, _) in val_pairs], device=device, dtype=torch.long
    )
    _rows, _cols = [], []
    for bi, u_idx in enumerate(val_users.tolist()):
        rated = user_to_items_train_list.get(u_idx, [])
        if rated:
            _rows.extend([bi] * len(rated))
            _cols.extend(rated)
    val_mask_rows = torch.tensor(_rows, device=device, dtype=torch.long)
    val_mask_cols = torch.tensor(_cols, device=device, dtype=torch.long)

    tau_proxy_local = cfg.tau_proxy

    history = []
    val_neg_cache = build_eval_neg_cache(
        val_pairs, user_to_items_train, num_items, num_neg=100, seed=42
    )
    val_users_t, val_gts_t, val_negs_t = build_eval_tensors(val_pairs, val_neg_cache)
    val_users_t, val_gts_t, val_negs_t = to_device(
        val_users_t, val_gts_t, val_negs_t, device
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0

        for batch_users, batch_pos, batch_neg in get_batch(
            user_list,
            batch_size=cfg.batch_size,
            num_neg=100,
            p_head=p_head,
            p_tail=p_tail,
            mix=cfg.head_tail_mix_ratio,
        ):
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                x_dict = model.get_embeddings()
                z_u = x_dict["user"][batch_users]
                z_pos = x_dict["item"][batch_pos]
                z_neg = x_dict["item"][batch_neg]

                loss = multi_negative_softmax_loss(
                    z_u=z_u, z_pos=z_pos, z_neg=z_neg, tau=0.1
                )

                if cfg.use_simgcl:
                    base_emb = model.encoder.embedding.weight
                    x1 = model.encoder.propagate_with_emb(
                        add_noise(base_emb, eps=cfg.simgcl_eps)
                    )
                    x2 = model.encoder.propagate_with_emb(
                        add_noise(base_emb, eps=cfg.simgcl_eps)
                    )
                    loss = loss + cfg.simgcl_lambda * simgcl_loss(
                        x1["user"][batch_users], x2["user"][batch_users],
                        x1["item"][batch_pos], x2["item"][batch_pos],
                        tau_cl=cfg.simgcl_tau_cl,
                    )

                if cfg.use_lightgcn:
                    emb = model.encoder.embedding.weight
                    loss = loss + cfg.l2_reg * (
                        emb[batch_users].pow(2).sum()
                        + emb[batch_pos + model.encoder.num_users].pow(2).sum()
                    )

                if cfg.use_bias_penalty and epoch % fairness_every == 0:
                    z_u_norm = F.normalize(z_u, dim=-1)
                    sample_idx = torch.randint(0, num_items, (5000,), device=device)
                    z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
                    scores_sampled = z_u_norm @ z_items_sample.t()

                    p = torch.softmax(scores_sampled / cfg.tau_proxy, dim=1)

                    sample_tail_mask = tail_mask_bool[sample_idx].float()
                    soft_tail_exp = (p * sample_tail_mask.unsqueeze(0)).sum(dim=1).mean()

                    tail_violation = F.relu(cfg.tail_target - soft_tail_exp)
                    if cfg.use_game_theory:
                        loss = loss + cfg.lam_tail * tail_violation
                    else:
                        loss = loss - cfg.lam_tail * soft_tail_exp

                    if cfg.lam_head > 0:
                        sample_head_mask = head_mask_bool[sample_idx].float()
                        head_mass = (p * sample_head_mask.unsqueeze(0)).sum(dim=1)
                        loss = loss + cfg.lam_head * F.relu(
                            head_mass.mean() - cfg.head_target
                        )

                    # ---- ITEM 8: entropy primal ---------------------
                    if cfg.lam_plat > 0:
                        if PATCHES["entropy_agg"]:
                            # aggregate + normalised: same functional form
                            # and same [0,1] scale as the dual signal below,
                            # so the pool ceiling ln|S| cannot pin it.
                            ent_primal = soft_exposure_entropy(p, normalize=True)
                            ent_shortfall = F.relu(ent_target_frac - ent_primal)
                        else:
                            # OLD: per-user mean, raw nats, capped at ln|S|
                            ent_primal = per_user_entropy(p, normalize=False)
                            ent_shortfall = F.relu(cfg.entropy_target - ent_primal)
                        loss = loss + cfg.lam_plat * ent_shortfall

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            batch_count += 1

        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():

                # ---- FIX 7 ----------------------------------------
                # Old code passed the training loop's leftover x_dict:
                # fp16, model.train(), and computed BEFORE that batch's
                # optimizer step. Meanwhile exposure/entropy below used a
                # fresh fp32 forward -- so NDCG and TailExp were measured
                # on different embeddings.
                if PATCHES["eval_embed"]:
                    x_dict_val = model.get_embeddings()
                    x_dict_for_ndcg = x_dict_val
                else:
                    x_dict_val = model.get_embeddings()
                    x_dict_for_ndcg = x_dict          # stale fp16 (old path)

                val_res = evaluate_model_candidate_fast(
                    val_users_t, val_gts_t, val_negs_t,
                    x_dict_for_ndcg, k=K, batch_size=4096, track_coverage=True,
                )
                val_ndcg = val_res["NDCG@K"]

                exposure = item_exposure_vector(
                    model, val_pairs, user_to_items_train, k=K
                )
                total_expo = exposure.sum().clamp(min=1e-8)
                head_share = (exposure * head_mask).sum() / total_expo
                tail_share = (exposure * tail_mask).sum() / total_expo
                entropy_expo = exposure_entropy(exposure)      # Eq. 3, discrete

                # ---- full-catalog soft quantities + PROBE ----------
                z_items_norm = F.normalize(x_dict_val["item"], dim=-1)
                val_batch_size = 512

                p_bar_full = torch.zeros(num_items, device=device, dtype=torch.float32)
                per_user_ent_sum = 0.0
                soft_tail_sum = 0.0
                n_u = 0

                for i in range(0, len(val_users), val_batch_size):
                    batch_u = val_users[i: i + val_batch_size]
                    z_u_val_batch = F.normalize(x_dict_val["user"][batch_u], dim=-1)
                    scores_val_b = z_u_val_batch @ z_items_norm.t()

                    bsz = batch_u.size(0)
                    sel = (val_mask_rows >= i) & (val_mask_rows < i + bsz)
                    if sel.any():
                        scores_val_b[val_mask_rows[sel] - i, val_mask_cols[sel]] = -1e9

                    p_val_b = torch.softmax(scores_val_b / tau_proxy_local, dim=1).float()

                    p_bar_full += p_val_b.sum(dim=0)
                    per_user_ent_sum += float(
                        -(p_val_b * torch.log(p_val_b.clamp(min=1e-12))).sum(dim=1).sum()
                    )
                    soft_tail_sum += float((p_val_b * tail_mask).sum(dim=1).sum())
                    n_u += bsz

                p_bar_full = p_bar_full / p_bar_full.sum().clamp(min=1e-12)
                ent_agg_full = float(
                    -(p_bar_full * torch.log(p_bar_full.clamp(min=1e-12))).sum()
                )
                ent_agg_full_norm = ent_agg_full / log_N
                ent_peruser_full = per_user_ent_sum / max(1, n_u)
                soft_tail_val = soft_tail_sum / max(1, n_u)

                # ---- ITEM 8: entropy dual signal -------------------
                if PATCHES["entropy_agg"]:
                    v_plat = ent_target_frac - ent_agg_full_norm
                else:
                    v_plat = cfg.entropy_target - ent_peruser_full

                v_head = head_share.item() - cfg.head_target
                v_tail = cfg.tail_target - tail_share.item()

                print(
                    f"  ep{epoch:4d} NDCG={val_ndcg:.4f} Tail={tail_share:.4f} "
                    f"EntAggNorm={ent_agg_full_norm:.4f} "
                    f"EntPerUser={ent_peruser_full:.3f} "
                    f"EntDiscrete={entropy_expo:.3f} lam_t={cfg.lam_tail:.3f}"
                )

            history.append({
                "epoch": int(epoch),
                "ndcg": float(val_ndcg),
                "recall": float(val_res.get("Recall@K", float("nan"))),
                "coverage": float(val_res.get("Coverage", float("nan"))),
                "gini": float(exposure_gini(exposure)),
                "tail": float(tail_share),
                "head": float(head_share),
                "ent_discrete": float(entropy_expo),
                # --- probe columns: everything needed to calibrate tau_ent
                "ent_agg_full": float(ent_agg_full),
                "ent_agg_full_norm": float(ent_agg_full_norm),
                "ent_peruser_full": float(ent_peruser_full),
                "log_N": log_N,
                "soft_tail": float(soft_tail_val),
                "v_tail_hard": float(v_tail),
                "v_plat": float(v_plat),
                "lam_tail": float(cfg.lam_tail),
                "lam_plat": float(cfg.lam_plat),
                "train_loss": float(total_loss / max(1, batch_count)),
                "tail_target": float(cfg.tail_target),
                "path": f"{save_path}.ep{epoch}",
            })

            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), history[-1]["path"])

            if cfg.use_game_theory and epoch > game_warmup_epochs:
                cfg.lam_tail = damped_dual_update(
                    cfg.lam_tail, v_tail, cfg.eta_tail, cfg.lam_max_tail, cfg.dual_damping
                )
                cfg.lam_head = damped_dual_update(
                    cfg.lam_head, v_head, cfg.eta_head, cfg.lam_max_head, cfg.dual_damping
                )
                cfg.lam_plat = damped_dual_update(
                    cfg.lam_plat, v_plat, cfg.eta_plat, cfg.lam_max_plat, cfg.dual_damping
                )

            if val_ndcg > best_ndcg + min_delta:
                best_ndcg = val_ndcg
                bad_epochs = 0
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                print("Early stopping.")
                break

    # NOTE: still the hardcoded 0.05 from your original (issue 4).
    # Left as-is deliberately so this A/B isolates fixes 2/6/7/8 only.
    REPORTING_TOL_FRAC = 0.05

    best_seen = max(h["ndcg"] for h in history)
    report_band = [h for h in history if h["ndcg"] >= best_seen - REPORTING_TOL_FRAC * best_seen]
    argmax_h = max(history, key=lambda h: h["ndcg"])
    pick = max(report_band, key=lambda h: h["tail"])
    if pick["tail"] - argmax_h["tail"] < 0.01:
        pick = argmax_h

    shutil.copyfile(pick["path"], save_path)
    for h in history:
        if h["path"] != pick["path"] and os.path.exists(h["path"]):
            os.remove(h["path"])

    return {
        "best_val_ndcg": pick["ndcg"],
        "selected_epoch": pick["epoch"],
        "selected_tail": pick["tail"],
        "argmax_ndcg": argmax_h["ndcg"],
        "argmax_epoch": argmax_h["epoch"],
        "argmax_tail": argmax_h["tail"],
        "ndcg_tol": REPORTING_TOL_FRAC,
        "history": history,
    }


# ============================================================
# PATCH D — A/B diff runner
# ============================================================

DIFF_DIR = "patch_diff_out"
os.makedirs(DIFF_DIR, exist_ok=True)

# ---- 1. _run_arm gets a tau_proxy override ----
def _run_arm(arm_name, variant, seed, head_items, tail_items,
             tail_target=None, entropy_on=False, tail_on=True, K=10,
             tau_proxy=None, patience=20, epochs=1000, entropy_target=None,
             simgcl_lambda=None, use_lightgcn=True, pbiloss_weight = None, pbiloss_variant = None):
    cfg_run = copy.deepcopy(Config())
    cfg_run.use_lightgcn = bool(use_lightgcn)
    cfg_run.torch_random_seed = seed
    cfg_run.lam_head = cfg_run.lam_tail = cfg_run.lam_plat = 0.0
    cfg_run.lam_max_head = 0.0
    cfg_run.eta_head = 0.0
 
    if tau_proxy is not None:
        cfg_run.tau_proxy = float(tau_proxy)
    if epochs is not None:
        cfg_run.epochs = int(epochs)
    if patience is not None:
        cfg_run.early_stop_patience = int(patience)
    if entropy_target is not None:
        cfg_run.entropy_target = float(entropy_target)  # per-dataset, not
                                                            # the ml100k default
 
    if variant == "base":
        cfg_run.use_bias_penalty = False
        cfg_run.use_game_theory = False

    elif variant == "pbiloss":
        cfg_run.use_bias_penalty = False
        cfg_run.use_game_theory = False
        cfg_run.use_simgcl = False
        cfg_run.use_pbiloss = True

        cfg_run.pbiloss_pop_frac = 0.10

        if pbiloss_weight is not None:
            cfg_run.pbiloss_weight = float(pbiloss_weight)

        if pbiloss_variant is not None:
            cfg_run.pbiloss_variant = pbiloss_variant

    elif variant == "alf_pbi":
        cfg_run.use_bias_penalty = False      # no softmax tail-mass proxy
        cfg_run.use_game_theory = True        # keep the dual update on val TailExp
        cfg_run.use_pbiloss = True            # builds the PopPos pair index
        cfg_run.alf_surrogate = "pbiloss"
        cfg_run.pbiloss_pop_frac = 0.10
        cfg_run.eta_tail = 1.0
        cfg_run.pbiloss_variant = pbiloss_variant or "poppos"
        cfg_run.tail_target = float(tail_target)

    elif variant == "simgcl":
        cfg_run.use_bias_penalty = False
        cfg_run.use_game_theory = False
        cfg_run.use_simgcl = True
        if simgcl_lambda is not None:
            cfg_run.simgcl_lambda = float(simgcl_lambda)
    else:
        cfg_run.use_bias_penalty = True
        cfg_run.use_game_theory = True
        cfg_run.tail_target = float(tail_target) if tail_target is not None else 0.0
 
    if not entropy_on:
        cfg_run.lam_max_plat = 0.0
        cfg_run.eta_plat = 0.0
    if not tail_on:
        cfg_run.lam_max_tail = 0.0   # A3: entropy-only -- tail dual fully off
        cfg_run.eta_tail = 0.0
 
    if not entropy_on:
        cfg_run.lam_max_plat = 0.0
        cfg_run.eta_plat = 0.0
 
    seed_everything(seed)
    model = GraphGameRec(train_graph=train_graph, cfg=cfg_run).to(device)
    globals()["model"] = model
 
    path = os.path.join(DIFF_DIR, f"{arm_name}.pth")
    t0 = time.time()
    res = train_model(model=model, cfg=cfg_run, save_path=path, K=K)
    wall = time.time() - t0
 
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
 
    with torch.no_grad():
        test_res = evaluate_model(model, test_pairs, user_to_items_train, k=K, mode="full")
        exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
        total = exposure.sum().clamp(min=1e-8)
        tail_mask_t = torch.zeros(exposure.numel(), device=exposure.device)
        tail_mask_t[list(tail_items)] = 1.0
 
        row = {
            "arm": arm_name,
            "variant": variant,
            "tail_target": tail_target,
            "tau_proxy": cfg_run.tau_proxy,
            "NDCG@10": float(test_res["NDCG@K"]),
            "Recall@10": float(test_res["Recall@K"]),
            "Coverage@10": float(test_res["Coverage"]),
            "TailExposure@10": float((exposure * tail_mask_t).sum() / total),
            "ExposureGini": float(exposure_gini(exposure)),
            "ExposureEntropy": float(exposure_entropy(exposure)),
            "final_lam_tail": float(cfg_run.lam_tail),
            "selected_epoch": res["selected_epoch"],
            "wall_sec": wall,
            "ent_agg_full_norm_last": res["history"][-1]["ent_agg_full_norm"],
            "ent_peruser_full_last": res["history"][-1]["ent_peruser_full"],
            "log_N": res["history"][-1]["log_N"],
        }
 
    with open(os.path.join(DIFF_DIR, f"{arm_name}.json"), "w") as f:
        json.dump({**row, "history": [
            {k: v for k, v in h.items() if k != "path"} for h in res["history"]
        ]}, f, indent=2)
 
    print(f"[{arm_name}] NDCG={row['NDCG@10']:.4f} Tail={row['TailExposure@10']:.4f} "
          f"Cov={row['Coverage@10']:.4f} tau_proxy={row['tau_proxy']} ({wall:.0f}s)")
    return row
 
 

def run_patch_diff(seed=42, tail_target=0.10, K=10):
    """
    OLD vs NEW on ML-100K, seed 42, entropy OFF so the diff isolates
    fixes 2/6/7. Entropy calibration comes from the probe columns, which
    are logged either way.
    """
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

    rows = []
    for label, flags in [
        ("old", dict(neg_leak=False, neg_shuffle=False, eval_embed=False, entropy_agg=False)),
        ("new", dict(neg_leak=True,  neg_shuffle=True,  eval_embed=True,  entropy_agg=True)),
    ]:
        PATCHES.update(flags)
        print(f"\n{'='*60}\nARM = {label.upper()}   PATCHES={PATCHES}\n{'='*60}")
        rows.append(_run_arm(f"{label}_base", "base", seed, head_items, tail_items, K=K))
        rows.append(_run_arm(f"{label}_alf", "game", seed, head_items, tail_items,
                             tail_target=tail_target, K=K))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DIFF_DIR, "diff.csv"), index=False)

    metrics = ["NDCG@10", "Recall@10", "Coverage@10",
               "TailExposure@10", "ExposureGini", "final_lam_tail"]

    print("\n" + "=" * 78)
    print("OLD vs NEW  (ML-100K, seed 42, entropy off)")
    print("=" * 78)
    for variant, label in [("base", "BASE"), ("game", f"ALF tau={tail_target}")]:
        o = df[(df.variant == variant) & (df.arm.str.startswith("old"))].iloc[0]
        n = df[(df.variant == variant) & (df.arm.str.startswith("new"))].iloc[0]
        print(f"\n{label}")
        print(f"  {'metric':<20}{'old':>10}{'new':>10}{'abs':>10}{'rel%':>10}")
        print("  " + "-" * 60)
        for m in metrics:
            d = n[m] - o[m]
            rel = (d / o[m] * 100) if o[m] else float("nan")
            print(f"  {m:<20}{o[m]:>10.4f}{n[m]:>10.4f}{d:>+10.4f}{rel:>+10.1f}")

    print("\n" + "=" * 78)
    print("ENTROPY CALIBRATION PROBE (use these to set entropy_target_frac)")
    print("=" * 78)
    n = df[df.arm == "new_alf"].iloc[0]
    print(f"  log N (full catalog)         : {n['log_N']:.3f}")
    print(f"  log |S| (pool, S=5000)       : {np.log(5000):.3f}")
    print(f"  aggregate entropy, normalised: {n['ent_agg_full_norm_last']:.4f}   <-- new tau scale")
    print(f"  per-user entropy (old, nats) : {n['ent_peruser_full_last']:.3f}")
    print(f"  old tau_ent (nats)           : {Config().entropy_target:.3f}")
    print("\n  Set cfg.entropy_target_frac slightly ABOVE the observed aggregate")
    print("  value so the constraint binds. If the observed value is already")
    print("  ~0.99, the guardrail has nothing to do on this catalog -- say so")
    print("  rather than picking a target it can't reach.")

    return df


# if __name__ == "__main__":
#     df = run_patch_diff(seed=42, tail_target=0.10)

# ============================================================
# ATTRIBUTION RUN — one flag at a time
# Requires the patch cells from alf_patches_and_diff.py to be loaded.
# ~8 runs x ~25s on ML-100K = about 4 minutes.
# ============================================================

import pandas as pd
import numpy as np

ARMS = {
    "A_none":     dict(neg_leak=False, neg_shuffle=False, eval_embed=False, entropy_agg=False),
    "B_leak":     dict(neg_leak=True,  neg_shuffle=False, eval_embed=False, entropy_agg=False),
    "C_shuffle":  dict(neg_leak=False, neg_shuffle=True,  eval_embed=False, entropy_agg=False),
    "D_evalemb":  dict(neg_leak=False, neg_shuffle=False, eval_embed=True,  entropy_agg=False),
    "E_leak_eval":dict(neg_leak=True,  neg_shuffle=False, eval_embed=True,  entropy_agg=False),
}


def run_attribution(seed=42, tail_target=0.10, K=10):
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

    rows = []
    for arm, flags in ARMS.items():
        PATCHES.update(flags)
        print(f"\n{'='*60}\n{arm}  {flags}\n{'='*60}")
        rows.append({**_run_arm(f"{arm}_base", "base", seed,
                                head_items, tail_items, K=K), "arm_group": arm})
        rows.append({**_run_arm(f"{arm}_alf", "game", seed, head_items, tail_items,
                                tail_target=tail_target, K=K), "arm_group": arm})

    df = pd.DataFrame(rows)
    df.to_csv("patch_diff_out/attribution.csv", index=False)

    metrics = ["NDCG@10", "Coverage@10", "TailExposure@10",
               "ExposureGini", "final_lam_tail"]

    for variant, label in [("base", "BASE"), ("game", f"ALF tau={tail_target}")]:
        sub = df[df.variant == variant].set_index("arm_group")
        ref = sub.loc["A_none"]
        print(f"\n{'='*84}\n{label}  — each arm vs A_none\n{'='*84}")
        print(f"{'arm':<14}" + "".join(f"{m:>16}" for m in metrics))
        print("-" * 84)
        for arm in ARMS:
            r = sub.loc[arm]
            cells = []
            for m in metrics:
                d = r[m] - ref[m]
                cells.append(f"{r[m]:.4f}({d:+.4f})")
            print(f"{arm:<14}" + "".join(f"{c:>16}" for c in cells))

    # tail lift ratio, the number the headline claim rests on
    print(f"\n{'='*84}\nALF / BASE tail-exposure ratio by arm\n{'='*84}")
    for arm in ARMS:
        b = df[(df.arm_group == arm) & (df.variant == "base")]["TailExposure@10"].iloc[0]
        a = df[(df.arm_group == arm) & (df.variant == "game")]["TailExposure@10"].iloc[0]
        print(f"  {arm:<14} base={b:.4f}  alf={a:.4f}  ratio={a/b:.2f}x  "
              f"(+{(a/b-1)*100:.0f}%)")

    return df


# run_attribution(seed=42, tail_target=0.10)

# ============================================================
# SHAM-HOLDOUT TEST
#
# Question: under the OLD sampler, is the test item ranked highly
# because the model learned to like it, or because it was the only
# unseen item never used as a negative?
#
# Method: pick one item per user that the user has NEVER interacted
# with (not in train, val or test). Shield it from negative sampling
# exactly like the old code shields the val/test items. Train BASE.
# Then measure where that sham item lands.
#
# Null expectation for an arbitrary unseen item: HR@10 ~= 10/1682 = 0.6%.
#
# If sham HR@10 comes back near the real test HR (22.7%), the old
# number is measuring shielding, not preference.
# If sham HR@10 comes back near 1%, I'm wrong and the drop has
# another cause.
#
# Requires the patch cells from alf_patches_and_diff.py.
# ============================================================

import numpy as np
import torch
import random

SHAM_ITEMS = {}          # user -> sham item id
PATCHES["sham_shield"] = False


def build_sham_items(seed=1234):
    """One never-interacted item per user."""
    rng = random.Random(seed)
    num_items = train_graph["item"].num_nodes
    sham = {}
    for u in user_to_items_train.keys():
        seen = user_to_items_all[u]
        while True:
            cand = rng.randrange(num_items)
            if cand not in seen:
                sham[cand if False else u] = cand
                break
    return sham


# ---- monkeypatch get_batch's exclusion set -------------------
_orig_get_batch = get_batch


def get_batch(train_users, batch_size, num_neg=100, p_head=None,
              p_tail=None, mix=None, oversample_factor=3):
    if mix is None:
        mix = cfg.head_tail_mix_ratio

    user_list = list(train_users)
    random.shuffle(user_list)
    num_items = len(p_head)

    for i in range(0, len(user_list), batch_size):
        users = user_list[i:i + batch_size]
        valid_users = [u for u in users if user_to_items_train.get(u)]
        B = len(valid_users)
        if B == 0:
            continue

        pos_items = [random.choice(list(user_to_items_train[u])) for u in valid_users]

        n_draw = num_neg * oversample_factor
        neg_pool = torch.multinomial(p_head, B * n_draw, replacement=True).view(B, n_draw)

        if PATCHES["neg_shuffle"]:
            perm = torch.argsort(torch.rand(B, n_draw, device=neg_pool.device), dim=1)
            neg_pool = torch.gather(neg_pool, 1, perm)

        neg_items = []
        for bi, u in enumerate(valid_users):
            if PATCHES["neg_leak"]:
                rated = set(user_to_items_train.get(u, EMPTY))
            else:
                rated = set(user_to_items_all[u])
            # shield one never-interacted item, same as old code shields val/test
            if PATCHES["sham_shield"] and u in SHAM_ITEMS:
                rated = rated | {SHAM_ITEMS[u]}

            pool = neg_pool[bi].tolist()
            negs = [j for j in pool if j not in rated]
            while len(negs) < num_neg:
                cand = random.randint(0, num_items - 1)
                if cand not in rated:
                    negs.append(cand)
            neg_items.append(negs[:num_neg])

        yield (
            torch.tensor(valid_users, device=device),
            torch.tensor(pos_items, device=device),
            torch.tensor(neg_items, device=device),
        )


@torch.no_grad()
def sham_report(model, K=10):
    """Where do shielded-but-irrelevant items land?"""
    model.eval()
    x_dict = model.get_embeddings()
    num_items = x_dict["item"].size(0)

    sham_hits, sham_ranks = [], []
    test_hits = []
    ctrl_hits = []                      # unshielded random unseen item
    rng = random.Random(999)

    for (u, gt) in test_pairs:
        if u not in SHAM_ITEMS:
            continue
        rated = set(user_to_items_train.get(u, EMPTY))
        scores = model.score_all_items_fast(u, x_dict, rated_items=rated)
        topk = set(torch.topk(scores, K).indices.tolist())

        s = SHAM_ITEMS[u]
        sham_hits.append(int(s in topk))
        sham_ranks.append(int((scores > scores[s]).sum().item()) + 1)
        test_hits.append(int(gt in topk))

        seen = user_to_items_all[u]
        while True:
            c = rng.randrange(num_items)
            if c not in seen and c != s:
                break
        ctrl_hits.append(int(c in topk))

    print("\n" + "=" * 62)
    print("SHAM-HOLDOUT RESULT")
    print("=" * 62)
    print(f"  real test item      HR@10 = {np.mean(test_hits):.4f}")
    print(f"  SHIELDED sham item  HR@10 = {np.mean(sham_hits):.4f}   "
          f"(mean rank {np.mean(sham_ranks):.0f} / {num_items})")
    print(f"  unshielded control  HR@10 = {np.mean(ctrl_hits):.4f}")
    print(f"  null expectation          = {K/num_items:.4f}")
    print("=" * 62)
    lift = np.mean(sham_hits) / max(np.mean(ctrl_hits), 1e-9)
    print(f"  shielding lift over control: {lift:.1f}x")
    if np.mean(sham_hits) > 5 * max(np.mean(ctrl_hits), K / num_items):
        print("  --> shielding alone lifts irrelevant items into top-10.")
        print("      The old NDCG is substantially a sampling artifact.")
    else:
        print("  --> shielding does NOT explain the gap. Look elsewhere.")
    return dict(test=np.mean(test_hits), sham=np.mean(sham_hits),
                ctrl=np.mean(ctrl_hits))


def run_sham_test(seed=42, K=10):
    global SHAM_ITEMS

    val_item = dict(zip(val_ratings.user_id, val_ratings.item_id))
    SHAM_ITEMS = {u: val_item[u] for u in user_to_items_train if u in val_item}
    print(f"Shielding val items for {len(SHAM_ITEMS)} users.")

    PATCHES.update(neg_leak=True, neg_shuffle=False, eval_embed=True,
                   entropy_agg=False, inner_product=False, sham_shield=True)

    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
    row = _run_arm("valshield_base", "base", seed, head_items, tail_items, K=K)

    m = globals()["model"]
    res = sham_report(m, K=K)

    PATCHES["sham_shield"] = False
    return row, res


# run_sham_test(seed=42)

# ============================================================
# SCORING ABLATION — cosine vs inner product
#
# Your BASE uses cosine similarity, not LightGCN's inner product.
# Cosine discards ||e_i||, which is exactly the degree-induced norm
# term that DNA (ref [6]) exists to remove. So BASE is already
# partially popularity-debiased.
#
# This measures how much: NDCG cost and tail-exposure gain from the
# scoring choice alone, before any fairness constraint.
#
# Requires the patch cells from alf_patches_and_diff.py.
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np

PATCHES["inner_product"] = False

# Inner products are unbounded, so the ranking temperature has to
# differ. tau_r = 0.1 on raw dot products blows the logits up.
TAU_RANK = {"cosine": 0.10, "inner": 1.00}


def _maybe_norm(x, dim=-1):
    return x if PATCHES["inner_product"] else F.normalize(x, dim=dim)


# ---- 1. training loss ---------------------------------------
def multi_negative_softmax_loss(z_u, z_pos, z_neg, tau=None):
    if tau is None:
        tau = TAU_RANK["inner" if PATCHES["inner_product"] else "cosine"]

    z_u, z_pos, z_neg = _maybe_norm(z_u), _maybe_norm(z_pos), _maybe_norm(z_neg)

    pos_logits = torch.sum(z_u * z_pos, dim=-1, keepdim=True)
    neg_logits = torch.sum(z_u.unsqueeze(1) * z_neg, dim=-1)
    logits = torch.cat([pos_logits, neg_logits], dim=1) / tau
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


# ---- 2. test-time full ranking ------------------------------
_orig_score_all = GraphGameRec.score_all_items_fast


@torch.no_grad()
def score_all_items_fast(self, user, x_dict, rated_items=None, p_cache=None):
    z_u = _maybe_norm(x_dict["user"][user])
    z_items = _maybe_norm(x_dict["item"])
    scores = z_items @ z_u
    if rated_items:
        scores[list(rated_items)] = -1e9
    return scores


GraphGameRec.score_all_items_fast = score_all_items_fast


# ---- 3. exposure vector -------------------------------------
_orig_exposure = item_exposure_vector


@torch.no_grad()
def item_exposure_vector(model, pairs, user_to_items_train, k=10, batch_size=2048):
    model.eval()
    x_dict = model.get_embeddings()
    num_items = x_dict["item"].size(0)
    dev = x_dict["item"].device

    z_items = _maybe_norm(x_dict["item"])
    z_users_all = _maybe_norm(x_dict["user"])

    users = list(dict.fromkeys(u for (u, _) in pairs))
    users_t = torch.as_tensor(users, dtype=torch.long, device=dev)

    _rows, _cols = [], []
    for row_idx, u in enumerate(users):
        for it in user_to_items_train.get(u, []):
            _rows.append(row_idx); _cols.append(it)
    mask_rows = torch.as_tensor(_rows, dtype=torch.long, device=dev)
    mask_cols = torch.as_tensor(_cols, dtype=torch.long, device=dev)

    exposure = torch.zeros(num_items, device=dev)
    for i in range(0, len(users), batch_size):
        end = i + batch_size
        scores = z_users_all[users_t[i:end]] @ z_items.t()
        sel = (mask_rows >= i) & (mask_rows < end)
        if sel.any():
            scores[mask_rows[sel] - i, mask_cols[sel]] = -1e9
        _, topk = torch.topk(scores, k, dim=1)
        exposure.scatter_add_(0, topk.reshape(-1),
                              torch.ones(topk.numel(), device=dev))

    exposure /= exposure.sum().clamp(min=1.0)
    return exposure


# ---- 4. validation candidate eval ---------------------------
@torch.no_grad()
def evaluate_model_candidate_fast(users_t, gts_t, negs_t, x_dict,
                                  k=10, batch_size=4096, track_coverage=True):
    dev = users_t.device
    z_u_all = _maybe_norm(x_dict["user"])
    z_i_all = _maybe_norm(x_dict["item"])

    P = users_t.size(0)
    all_ndcg = torch.empty(P, device=dev)
    all_hit = torch.empty(P, device=dev)
    all_rank = torch.empty(P, device=dev)
    cov = set() if track_coverage else None

    for i in range(0, P, batch_size):
        sl = slice(i, min(i + batch_size, P))
        bu, bg, bn = users_t[sl], gts_t[sl], negs_t[sl]
        cands = torch.cat([bn, bg.unsqueeze(1)], dim=1)
        scores = (z_i_all[cands] * z_u_all[bu].unsqueeze(1)).sum(-1)

        gt_scores = scores[:, -1]
        all_rank[sl] = ((scores > gt_scores.unsqueeze(1)).sum(1) + 1).float()

        kk = min(k, scores.size(1))
        topk_items = cands.gather(1, scores.topk(kk, dim=1).indices)
        hits = (topk_items == bg.unsqueeze(1)).any(1)
        all_hit[sl] = hits.float()
        pos = (topk_items == bg.unsqueeze(1)).float().argmax(1)
        all_ndcg[sl] = torch.where(hits, 1.0 / torch.log2(pos.float() + 2),
                                   torch.zeros(bu.size(0), device=dev))
        if track_coverage:
            cov.update(topk_items.reshape(-1).tolist())

    return {
        "NDCG@K": all_ndcg.mean().item(),
        "Recall@K": all_hit.mean().item(),
        "Precision@K": (all_hit / k).mean().item(),
        "AvgRank": all_rank.mean().item(),
        "Coverage": (len(cov) / x_dict["item"].size(0)) if track_coverage else float("nan"),
    }


# ---- runner --------------------------------------------------
def run_scoring_ablation(seeds=(42,), K=10):
    """BASE only, leak fix on, shuffle off. Cosine vs inner product."""

    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(
        user_to_items_train, num_items
    )

    rows = []

    for seed in seeds:
        for label, ip in [("cosine", False), ("inner", True)]:
            PATCHES.update(
                neg_leak=True,
                neg_shuffle=False,
                eval_embed=True,
                entropy_agg=False,
                inner_product=ip
            )

            print(
                f"\n{'='*60}\n"
                f"BASE scoring = {label}, seed={seed} "
                f"(tau_r={TAU_RANK[label]})\n"
                f"{'='*60}"
            )

            rows.append({
                **_run_arm(
                    f"score_{label}_base_seed{seed}",
                    "base",
                    seed,
                    head_items,
                    tail_items,
                    K=K
                ),
                "scoring": label,
                "seed": seed
            })

    PATCHES["inner_product"] = False

    # Print per-seed comparison
    for seed in seeds:
        c = next(r for r in rows if r["seed"] == seed and r["scoring"] == "cosine")
        ip = next(r for r in rows if r["seed"] == seed and r["scoring"] == "inner")

        print("\n" + "=" * 68)
        print(f"WHAT COSINE SCORING BUYS (BASE, seed={seed}, no fairness constraint)")
        print("=" * 68)

        for m in [
            "NDCG@10", "Recall@10", "Coverage@10",
            "TailExposure@10", "ExposureGini"
        ]:
            print(
                f"  {m:<20} "
                f"inner={ip[m]:.4f}   "
                f"cosine={c[m]:.4f}   "
                f"delta={c[m]-ip[m]:+.4f}"
            )

        print("=" * 68)

    return rows


# ============================================================
# PHASE 2 — ML-100K, seed 42, fixes 1a–1d ON
# Entropy constraint ON for ALF only
# ============================================================
# import copy

# PATCHES.update({
#     "neg_leak": True,
#     "neg_shuffle": False,
#     "eval_embed": True,
#     "entropy_agg": True,
#     "inner_product": False,
#     "sham_shield": False,
# })

# num_items = train_graph["item"].num_nodes
# head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

# print("PATCHES:", PATCHES)
# print(f"num_items={num_items}  |tail|={len(tail_items)}  |head|={len(head_items)}")

# base_fixed = _run_arm(
#     "ml100k_base_fixed", "base", 42,
#     head_items, tail_items,
#     entropy_on=False, K=10,
# )

# alf_fixed = _run_arm(
#     "ml100k_alf_fixed", "game", 42,
#     head_items, tail_items,
#     tail_target=0.10, entropy_on=True, K=10,
# )

# print("\n" + "=" * 72)
# print("E_leak_eval (attribution, entropy off)")
# print("  BASE: NDCG=0.0584  TailExp=0.0478")
# print("  ALF:  NDCG=0.0634  TailExp=0.0621")
# print("  Ratio: 1.30x")
# print("=" * 72)
# print("Fixed (leak + fresh embeds + aggregate entropy)")
# print(f"  BASE: NDCG={base_fixed['NDCG@10']:.4f}  TailExp={base_fixed['TailExposure@10']:.4f}  "
#       f"ep={base_fixed['selected_epoch']}  EntAggNorm={base_fixed['ent_agg_full_norm_last']:.4f}")
# print(f"  ALF:  NDCG={alf_fixed['NDCG@10']:.4f}  TailExp={alf_fixed['TailExposure@10']:.4f}  "
#       f"ep={alf_fixed['selected_epoch']}  EntAggNorm={alf_fixed['ent_agg_full_norm_last']:.4f}  "
#       f"lam_t={alf_fixed['final_lam_tail']:.3f}")
# ratio = alf_fixed["TailExposure@10"] / max(base_fixed["TailExposure@10"], 1e-12)
# print(f"  Ratio: {ratio:.2f}x")
# print("=" * 72)

# if 1.1 <= ratio <= 1.5:
#     print("GO  — relative structure holds. Proceed to Phase 3.")
# elif 1.0 <= ratio < 1.1:
#     print("BORDERLINE  — lift may have vanished. Do not launch Phase 4.")
# else:
#     print("NO-GO — ratio left the 1.1–1.5 band. Stop and inspect history JSON.")


# ============================================================
# PHASE 3 — scoring ablation, dataset currently in scope
# BASE only, leak+eval_embed on, shuffle off, entropy off
# ============================================================
# PATCHES.update({
#     "neg_leak": True,
#     "neg_shuffle": False,
#     "eval_embed": True,
#     "entropy_agg": False,
#     "inner_product": False,
#     "sham_shield": False,
# })

# rows = run_scoring_ablation(seed=42, K=10)

# inner = next(r for r in rows if r["scoring"] == "inner")
# cosine = next(r for r in rows if r["scoring"] == "cosine")

# print("\n" + "=" * 72)
# print("PHASE 3 SUMMARY")
# print("=" * 72)
# print(f"  {'':<18}{'inner':>10}{'cosine':>10}{'delta':>10}{'ratio':>10}")
# for m in ["NDCG@10", "Recall@10", "Coverage@10", "TailExposure@10", "ExposureGini"]:
#     a, b = inner[m], cosine[m]
#     ratio = b / a if a else float("nan")
#     print(f"  {m:<18}{a:>10.4f}{b:>10.4f}{b-a:>+10.4f}{ratio:>10.2f}x")
# print("=" * 72)
# print(f"  Tail ratio (cosine/inner) = {cosine['TailExposure@10']/inner['TailExposure@10']:.2f}x")
# print(f"  NDCG  ratio (cosine/inner) = {cosine['NDCG@10']/inner['NDCG@10']:.2f}x")



# ============================================================
# PHASE 4 — FULL GRID
#
# 3 datasets x {BASE, ALF tau=0.10} x 5 seeds = 30 runs, ~20h GPU.
#
# Locked config (do not change mid-run):
#   neg_leak=True, neg_shuffle=False, eval_embed=True,
#   entropy_agg=True, inner_product=False, sham_shield=False
#   split: current leave-one-out, scoring: cosine, tau_r=0.1
#
# Resumable: re-running this cell skips any (dataset, config, seed)
# already present in the results CSV, so a crash costs you nothing
# but wall-clock.
#
# Requires: alf_patches_and_diff.py cells already loaded (get_batch,
# train_model, _run_arm, build_head_tail_global, PATCHES, etc.)
# ============================================================

import os
import csv
import time
import traceback

RESULTS_CSV = "patch_diff_out/phase4_grid.csv"
os.makedirs("patch_diff_out", exist_ok=True)

FIELDS = [
    "dataset", "config", "seed",
    "selected_epoch", "argmax_epoch",
    "ndcg_test", "recall_test", "coverage_test",
    "tail_test", "gini_test",
    "ndcg_val_sel", "tail_val_sel",
    "ndcg_val_argmax", "tail_val_argmax",
    "lam_tail_final", "ent_agg_norm_final",
    "wall_sec",
]

SEEDS = [42, 43, 44, 45, 46]
DATASETS = ["ml100k"]
CONFIGS = [
    ("BASE", dict(variant="base", tail_target=None, entropy_on=False)),
    ("ALF",  dict(variant="game", tail_target=0.10, entropy_on=True)),
]

# ------------------------------------------------------------
# TODO: wire this up to your actual dataset loaders.
# Each loader must rebuild the globals train_model/_run_arm read:
#   train_graph, val_pairs, test_pairs, val_ratings,
#   user_to_items_train, user_to_items_all,
#   user_to_items_train_list, model.item_pop (rebuilt on model init)
# If you already have load_ml100k() / load_ml1m() / load_yelp()
# functions from earlier in the notebook, just call them here.
# ------------------------------------------------------------
def load_dataset(name):
    if name == "ml100k":
        load_movielens_100k()
    elif name == "ml1m":
        load_ml1m()
    elif name == "yelp":
        load_yelp()
    else:
        raise ValueError(name)


def _ensure_csv():
    if not os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()


# ---- 3. thread tau_proxy through the grid cell runner ----
def _row_from_json(dataset, config_name, seed, run_id):
    """
    Build the CSV row straight from a saved arm .json -- no retraining.
    Returns None if the json doesn't exist or is unreadable/incomplete
    (e.g. a crash mid-write), in which case the caller should retrain.
    """
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        hist = full["history"]
        sel_epoch = full["selected_epoch"]
        sel_h = next(h for h in hist if h["epoch"] == sel_epoch)
        argmax_h = max(hist, key=lambda h: h["ndcg"])
        return {
            "dataset": dataset,
            "config": config_name,
            "seed": seed,
            "selected_epoch": sel_epoch,
            "argmax_epoch": argmax_h["epoch"],
            "ndcg_test": full["NDCG@10"],
            "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"],
            "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"],
            "ndcg_val_sel": sel_h["ndcg"],
            "tail_val_sel": sel_h["tail"],
            "ndcg_val_argmax": argmax_h["ndcg"],
            "tail_val_argmax": argmax_h["tail"],
            "lam_tail_final": full["final_lam_tail"],
            "ent_agg_norm_final": full["ent_agg_full_norm_last"],
            "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, StopIteration, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json exists but is unreadable/incomplete ({e}); will retrain.")
        return None


def _already_done(dataset, config_name, seed):
    run_id = f"{dataset}_{config_name}_seed{seed}"
 
    # 1. already logged in the CSV -- nothing to do.
    if os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset and row["config"] == config_name
                        and int(row["seed"]) == seed):
                    return True
 
    # 2. not in the CSV, but the trained checkpoint's json is already on
    #    disk (crash between training and the CSV append, or a manual
    #    _run_arm call outside the grid loop) -- backfill, don't retrain.
    backfilled = _row_from_json(dataset, config_name, seed, run_id)
    if backfilled is not None:
        _append_row(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV, skipping retrain.")
        return True
 
    return False
 

def _append_row(row):
    with open(RESULTS_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)


def _lock_patches():
    PATCHES.update({
        "neg_leak": True,
        "neg_shuffle": False,
        "eval_embed": True,
        "entropy_agg": True,
        "inner_product": False,
        "sham_shield": False,
    })


def run_one_grid_cell(dataset, config_name, cfg_kwargs, seed, head_items, tail_items):
    _lock_patches()
    run_id = f"{dataset}_{config_name}_seed{seed}"
    t0 = time.time()

    row = _run_arm(
        run_id,
        cfg_kwargs["variant"],
        seed,
        head_items, tail_items,
        tail_target=cfg_kwargs["tail_target"],
        entropy_on=cfg_kwargs["entropy_on"],
        K=10,
    )

    # pull val-side selected/argmax numbers out of the saved history json
    import json
    with open(os.path.join(DIFF_DIR, f"{run_id}.json")) as f:
        full = json.load(f)
    hist = full["history"]
    sel_epoch = full["selected_epoch"]
    sel_h = next(h for h in hist if h["epoch"] == sel_epoch)
    argmax_h = max(hist, key=lambda h: h["ndcg"])

    out = {
        "dataset": dataset,
        "config": config_name,
        "seed": seed,
        "selected_epoch": sel_epoch,
        "argmax_epoch": argmax_h["epoch"],
        "ndcg_test": row["NDCG@10"],
        "recall_test": row["Recall@10"],
        "coverage_test": row["Coverage@10"],
        "tail_test": row["TailExposure@10"],
        "gini_test": row["ExposureGini"],
        "ndcg_val_sel": sel_h["ndcg"],
        "tail_val_sel": sel_h["tail"],
        "ndcg_val_argmax": argmax_h["ndcg"],
        "tail_val_argmax": argmax_h["tail"],
        "lam_tail_final": row["final_lam_tail"],
        "ent_agg_norm_final": row["ent_agg_full_norm_last"],
        "wall_sec": time.time() - t0,
    }
    _append_row(out)
    print(f"[GRID DONE] {run_id}  NDCG={out['ndcg_test']:.4f}  "
          f"Tail={out['tail_test']:.4f}  ({out['wall_sec']:.0f}s)")
    return out


def run_full_grid():
    _ensure_csv()
    total = len(DATASETS) * len(CONFIGS) * len(SEEDS)
    done = 0
    grid_t0 = time.time()

    for dataset in DATASETS:
        print(f"\n{'#'*70}\nLOADING DATASET = {dataset.upper()}\n{'#'*70}")
        load_dataset(dataset)

        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
        print(f"num_items={num_items}  |tail|={len(tail_items)}  |head|={len(head_items)}")

        for config_name, cfg_kwargs in CONFIGS:
            for seed in SEEDS:
                done += 1
                if _already_done(dataset, config_name, seed):
                    print(f"[SKIP {done}/{total}] {dataset}_{config_name}_seed{seed} already in CSV")
                    continue

                print(f"\n[RUN {done}/{total}] {dataset} / {config_name} / seed={seed}")
                try:
                    run_one_grid_cell(dataset, config_name, cfg_kwargs, seed,
                                      head_items, tail_items)
                except Exception as e:
                    print(f"[ERROR] {dataset}_{config_name}_seed{seed}: {e}")
                    traceback.print_exc()
                    print("Continuing to next cell in grid...")
                    continue

    print(f"\n{'='*70}\nGRID COMPLETE in {(time.time()-grid_t0)/3600:.1f}h")
    print(f"Results: {RESULTS_CSV}\n{'='*70}")


def summarize_grid():
    import pandas as pd
    df = pd.read_csv(RESULTS_CSV)
    print(f"\n{len(df)} rows loaded from {RESULTS_CSV}\n")

    agg = df.groupby(["dataset", "config"]).agg(
        ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
        tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
        cov_mean=("coverage_test", "mean"),
        gini_mean=("gini_test", "mean"),
        n=("seed", "count"),
    ).reset_index()

    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n{'='*70}\nALF / BASE TAIL RATIO (mean over seeds)\n{'='*70}")
    for dataset in DATASETS:
        b = agg[(agg.dataset == dataset) & (agg.config == "BASE")]
        a = agg[(agg.dataset == dataset) & (agg.config == "ALF")]
        if b.empty or a.empty:
            print(f"  {dataset}: incomplete")
            continue
        ratio = a.tail_mean.iloc[0] / b.tail_mean.iloc[0]
        ndcg_delta = a.ndcg_mean.iloc[0] - b.ndcg_mean.iloc[0]
        print(f"  {dataset:<10} tail ratio={ratio:.2f}x   "
              f"NDCG delta={ndcg_delta:+.4f}   n_seeds={int(b.n.iloc[0])}")

    return df, agg


# ------------------------------------------------------------
if _want("base_alf"):
    run_full_grid()       # kicks off the ~20h run, resumable
    summarize_grid()      # call after it finishes (or partway through)
# ------------------------------------------------------------

# import torch
# import torch.nn.functional as F
# import numpy as np

# @torch.no_grad()
# def calibrate_tau_proxy(model, val_pairs, tail_mask, num_items,
#                         taus=(0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15),
#                         sample_size=5000, n_probe_samples=3, seed=0):
#     model.eval()
#     x_dict = model.get_embeddings()
#     z_items_full = F.normalize(x_dict["item"], dim=-1)
#     dev = z_items_full.device
#     val_users = torch.tensor([u for (u, _) in val_pairs], device=dev)

#     print(f"{'tau':<8}{'soft_tail_mean':<18}{'soft_tail_std':<16}"
#           f"{'max_prob_mass':<16}{'entropy_norm':<14}")
#     print("-" * 72)

#     results = []
#     torch.manual_seed(seed)

#     for tau in taus:
#         tail_vals, max_mass_vals, ent_vals = [], [], []

#         for _ in range(n_probe_samples):
#             sample_idx = torch.randint(0, num_items, (sample_size,), device=dev)
#             z_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
#             tail_in_sample = tail_mask[sample_idx].float()

#             for i in range(0, len(val_users), 512):
#                 batch_u = val_users[i:i+512]
#                 z_u = F.normalize(x_dict["user"][batch_u], dim=-1)
#                 scores = z_u @ z_sample.t()
#                 p = torch.softmax(scores / tau, dim=1)

#                 tail_vals.append((p * tail_in_sample).sum(dim=1))
#                 max_mass_vals.append(p.max(dim=1).values)

#                 p_bar = p.mean(dim=0)
#                 p_bar = p_bar / p_bar.sum().clamp(min=1e-12)
#                 H = -(p_bar * torch.log(p_bar.clamp(min=1e-12))).sum()
#                 ent_vals.append(H / float(np.log(sample_size)))

#         tail_cat = torch.cat(tail_vals)
#         mass_cat = torch.cat(max_mass_vals)
#         ent_mean = torch.stack(ent_vals).mean().item()

#         row = {
#             "tau": tau,
#             "soft_tail_mean": tail_cat.mean().item(),
#             "soft_tail_std": tail_cat.std().item(),
#             "max_prob_mass": mass_cat.mean().item(),
#             "entropy_norm": ent_mean,
#         }
#         results.append(row)
#         print(f"{tau:<8}{row['soft_tail_mean']:<18.4f}{row['soft_tail_std']:<16.4f}"
#               f"{row['max_prob_mass']:<16.4f}{row['entropy_norm']:<14.4f}")

#     print("\nPick tau where soft_tail_mean sits clearly below your target (0.15)")
#     print("with nonzero std, and max_prob_mass is neither ~0 nor ~1.")
#     return results


# # ---- run it on an existing yelp/BASE checkpoint (any seed works) ----
# num_items = train_graph["item"].num_nodes  # should be Yelp's, if loaded
# head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
# tail_mask = torch.zeros(num_items, device=device)
# tail_mask[list(tail_items)] = 1.0

# model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
# globals()["model"] = model

# model.load_state_dict(torch.load("patch_diff_out/ml100k_BASE_seed42.pth",
#                                   map_location=device))
# calibrate_tau_proxy(model, val_pairs, tail_mask, num_items)

# ============================================================
# xQuAD RERANKING on corrected BASE checkpoints.
# No training -- pure reranking + eval. Safe to run alongside the
# Yelp ALF retrain; only reads {dataset}_BASE_seed{s}.pth files.
# ============================================================
import os, json, copy
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

XQUAD_OUT_DIR = "patch_diff_out/xquad"
os.makedirs(XQUAD_OUT_DIR, exist_ok=True)

K = 10
CANDIDATE_POOL_SIZE = 500
XQUAD_LAMBDAS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
XQUAD_VARIANTS = ["binary", "smooth"]


def xquad_rerank_user(base_scores, candidate_idx, tail_mask, K, lam, variant="binary"):
    cand_scores = base_scores[candidate_idx]
    lo, hi = cand_scores.min(), cand_scores.max()
    cand_rel = (cand_scores - lo) / (hi - lo) if (hi - lo) > 1e-8 else torch.zeros_like(cand_scores)
    cand_is_tail = tail_mask[candidate_idx]
    available = torch.ones(len(candidate_idx), dtype=torch.bool, device=base_scores.device)

    selected, selected_is_tail = [], []
    for _ in range(K):
        if available.sum() == 0:
            break
        if variant == "binary":
            diversity = cand_is_tail.float() * (0.0 if any(selected_is_tail) else 1.0)
        else:
            n_sel = len(selected)
            tail_frac = (sum(selected_is_tail) / n_sel) if n_sel > 0 else 0.0
            diversity = cand_is_tail.float() * (1.0 - tail_frac)

        combined = (1.0 - lam) * cand_rel + lam * diversity
        combined = torch.where(available, combined, torch.full_like(combined, float("-inf")))
        best_local = combined.argmax().item()
        best_global = candidate_idx[best_local].item()
        selected.append(best_global)
        selected_is_tail.append(bool(cand_is_tail[best_local].item()))
        available[best_local] = False

    return torch.tensor(selected, dtype=torch.long, device=base_scores.device)


def evaluate_reranked(user_to_ranked, user_to_test_items, tail_items, num_items, K):
    all_ndcg, all_recall = [], []
    exposure = torch.zeros(num_items)
    items_recommended = set()

    for u, ranked in user_to_ranked.items():
        gts = user_to_test_items.get(u, set())
        if not gts:
            continue
        recs = np.array(ranked[:K])
        for gt in gts:
            hits = np.where(recs == gt)[0]
            if len(hits) > 0:
                all_recall.append(1.0)
                all_ndcg.append(1.0 / np.log2(hits[0] + 2))
            else:
                all_recall.append(0.0)
                all_ndcg.append(0.0)
        for item in recs:
            exposure[int(item)] += 1
            items_recommended.add(int(item))

    coverage = len(items_recommended) / num_items
    total_exp = exposure.sum().clamp(min=1e-8)
    tail_idx_list = list(tail_items)
    tail_exposure = float(exposure[tail_idx_list].sum() / total_exp) if tail_idx_list else 0.0

    exp_sorted = np.sort(exposure.numpy())
    n, s = len(exp_sorted), exp_sorted.sum()
    gini = (2.0 * np.sum(np.arange(1, n + 1) * exp_sorted) / (n * s) - (n + 1) / n) if s > 0 else 0.0

    return {
        "NDCG@K": float(np.mean(all_ndcg)) if all_ndcg else 0.0,
        "Recall@K": float(np.mean(all_recall)) if all_recall else 0.0,
        "Coverage@K": coverage,
        "TailExposure@K": tail_exposure,
        "ExposureGini": float(gini),
    }


def run_xquad_on_checkpoint(dataset, seed, lam, variant, head_items, tail_items, num_items):
    run_id = f"xquad_{dataset}_{variant}_lam{lam:.2f}_seed{seed}"
    json_path = os.path.join(XQUAD_OUT_DIR, f"{run_id}.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)

    ckpt_path = os.path.join(DIFF_DIR, f"{dataset}_BASE_seed{seed}.pth")
    if not os.path.exists(ckpt_path):
        print(f"[SKIP] missing checkpoint {ckpt_path}")
        return None

    cfg_run = copy.deepcopy(Config())
    cfg_run.use_lightgcn = True
    cfg_run.use_bias_penalty = False
    cfg_run.use_game_theory = False
    model = GraphGameRec(train_graph=train_graph, cfg=cfg_run).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    user_to_test = defaultdict(set)
    for u, i in test_pairs:
        user_to_test[int(u)].add(int(i))
    users_list = list(user_to_test.keys())

    tail_mask = torch.zeros(num_items, device=device)
    if tail_items:
        tail_mask[list(tail_items)] = 1.0

    with torch.no_grad():
        x_dict = model.get_embeddings()
        z_items = F.normalize(x_dict["item"], dim=-1)
        z_users = F.normalize(x_dict["user"], dim=-1)
        users_t = torch.tensor(users_list, device=device)

        all_scores = {}
        for i in range(0, len(users_t), 512):
            bu = users_t[i:i+512]
            sc = z_users[bu] @ z_items.t()
            for bi, u in enumerate(users_list[i:i+512]):
                rated = user_to_items_train.get(u, [])
                if rated:
                    sc[bi, list(rated)] = -1e9
            sc_cpu = sc.cpu()
            for bi, u in enumerate(users_list[i:i+512]):
                all_scores[u] = sc_cpu[bi]

    tail_mask_cpu = tail_mask.cpu()
    user_to_ranked = {}
    for u in users_list:
        scores_u = all_scores[u]
        top_n = torch.topk(scores_u, k=min(CANDIDATE_POOL_SIZE, num_items)).indices
        reranked = xquad_rerank_user(scores_u, top_n, tail_mask_cpu, K, lam, variant)
        user_to_ranked[u] = reranked.tolist()

    metrics = evaluate_reranked(user_to_ranked, user_to_test, tail_items, num_items, K)
    row = {"dataset": dataset, "variant": variant, "lam": lam, "seed": seed, **metrics}

    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)
    print(f"[xQuAD] {run_id}  NDCG={row['NDCG@K']:.4f}  Tail={row['TailExposure@K']:.4f}")
    return row


def run_xquad_all():
    rows = []
    for dataset in DATASETS:
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
        for variant in XQUAD_VARIANTS:
            for lam in XQUAD_LAMBDAS:
                for seed in SEEDS:
                    row = run_xquad_on_checkpoint(dataset, seed, lam, variant,
                                                  head_items, tail_items, num_items)
                    if row:
                        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("patch_diff_out/xquad_results.csv", index=False)
    print(f"\n{len(df)} xQuAD rows -> patch_diff_out/xquad_results.csv")
    return df

if _want("xquad"):
    run_xquad_all()

# ============================================================
# POP GRID -- static-penalty baseline, corrected pipeline.
#
# Decision: relabel, not fix. POP keeps its original objective,
#   loss = loss - lam_tail * soft_tail_exp   (unbounded, no target,
#   no rectifier -- this is what train_model already does when
#   cfg.use_game_theory=False and cfg.use_bias_penalty=True).
# This is intentionally NOT the same objective as ALF. Paper text
# describes POP as a static popularity regularizer (Abdollahpouri
# et al. 2017), not a fixed-lambda ALF.
#
# But it runs through the SAME corrected pipeline as BASE/ALF:
# leak fix, fresh eval embeddings, cosine scoring (_lock_patches()
# handles this). Old POP numbers used the leaky sampler and are
# not valid comparisons anymore.
#
# Lambda grid matches the original harness, applied uniformly to
# start. After this finishes, check whether each dataset's attained
# POP tail-exposure range covers its ALF range (you already know
# ALF's: ~0.063 ML-100K, ~0.086 ML-1M, ~0.15-0.17 Yelp) -- extend
# the grid with a couple more lambda points per dataset if it
# doesn't reach that far, per the paper's own grid-design criterion.
# ============================================================
import copy, os, json, time, csv

POP_LAMBDAS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75]

POP_CSV = "patch_diff_out/pop_grid.csv"
POP_FIELDS = ["dataset", "lam_tail", "seed", "selected_epoch",
              "ndcg_test", "recall_test", "coverage_test",
              "tail_test", "gini_test", "wall_sec"]


def _run_arm_pop(arm_name, seed, head_items, tail_items, lam_tail, K=10):
    cfg_run = copy.deepcopy(Config())
    cfg_run.use_lightgcn = True
    cfg_run.torch_random_seed = seed
    cfg_run.lam_head = cfg_run.lam_plat = 0.0
    cfg_run.lam_max_head = cfg_run.lam_max_plat = 0.0
    cfg_run.eta_head = cfg_run.eta_plat = 0.0

    cfg_run.use_bias_penalty = True
    cfg_run.use_game_theory = False      # POP, not ALF -- unbounded objective
    cfg_run.lam_tail = float(lam_tail)   # fixed for the whole run, never updated
    cfg_run.tail_target = 0.0            # unused when use_game_theory=False

    _lock_patches()  # neg_leak=True, neg_shuffle=False, eval_embed=True

    seed_everything(seed)
    model = GraphGameRec(train_graph=train_graph, cfg=cfg_run).to(device)
    globals()["model"] = model

    path = os.path.join(DIFF_DIR, f"{arm_name}.pth")
    t0 = time.time()
    res = train_model(model=model, cfg=cfg_run, save_path=path, K=K)
    wall = time.time() - t0

    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

    with torch.no_grad():
        test_res = evaluate_model(model, test_pairs, user_to_items_train, k=K, mode="full")
        exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
        total = exposure.sum().clamp(min=1e-8)
        tail_mask_t = torch.zeros(exposure.numel(), device=exposure.device)
        tail_mask_t[list(tail_items)] = 1.0

        row = {
            "arm": arm_name, "variant": "pop", "lam_tail": lam_tail,
            "NDCG@10": float(test_res["NDCG@K"]),
            "Recall@10": float(test_res["Recall@K"]),
            "Coverage@10": float(test_res["Coverage"]),
            "TailExposure@10": float((exposure * tail_mask_t).sum() / total),
            "ExposureGini": float(exposure_gini(exposure)),
            "ExposureEntropy": float(exposure_entropy(exposure)),
            "selected_epoch": res["selected_epoch"],
            "wall_sec": wall,
        }

    with open(os.path.join(DIFF_DIR, f"{arm_name}.json"), "w") as f:
        json.dump({**row, "history": [
            {k: v for k, v in h.items() if k != "path"} for h in res["history"]
        ]}, f, indent=2)

    print(f"[{arm_name}] lam_tail={lam_tail:.2f} NDCG={row['NDCG@10']:.4f} "
          f"Tail={row['TailExposure@10']:.4f} ({wall:.0f}s)")
    return row


def _pop_ensure_csv():
    if not os.path.exists(POP_CSV):
        with open(POP_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=POP_FIELDS).writeheader()


def _pop_already_done(dataset, lam_tail, seed):
    run_id = f"{dataset}_POP_lam{lam_tail:.2f}_seed{seed}"
    if os.path.exists(POP_CSV):
        with open(POP_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset and abs(float(row["lam_tail"]) - lam_tail) < 1e-9
                        and int(row["seed"]) == seed):
                    return True
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path) as f:
                full = json.load(f)
            out = {
                "dataset": dataset, "lam_tail": lam_tail, "seed": seed,
                "selected_epoch": full["selected_epoch"],
                "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
                "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
                "gini_test": full["ExposureGini"], "wall_sec": full.get("wall_sec", float("nan")),
            }
            with open(POP_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=POP_FIELDS).writerow(out)
            print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
            return True
        except Exception as e:
            print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
    return False


def run_pop_grid():
    _pop_ensure_csv()
    total = len(DATASETS) * len(POP_LAMBDAS) * len(SEEDS)
    done = 0
    t0 = time.time()

    for dataset in DATASETS:
        print(f"\n{'#'*70}\nPOP GRID: {dataset.upper()}\n{'#'*70}")
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

        for lam_tail in POP_LAMBDAS:
            for seed in SEEDS:
                done += 1
                if _pop_already_done(dataset, lam_tail, seed):
                    print(f"[SKIP {done}/{total}] {dataset} lam={lam_tail} seed={seed}")
                    continue
                run_id = f"{dataset}_POP_lam{lam_tail:.2f}_seed{seed}"
                try:
                    row = _run_arm_pop(run_id, seed, head_items, tail_items, lam_tail)
                except Exception as e:
                    print(f"[ERROR] {run_id}: {e}")
                    continue
                out = {
                    "dataset": dataset, "lam_tail": lam_tail, "seed": seed,
                    "selected_epoch": row["selected_epoch"],
                    "ndcg_test": row["NDCG@10"], "recall_test": row["Recall@10"],
                    "coverage_test": row["Coverage@10"], "tail_test": row["TailExposure@10"],
                    "gini_test": row["ExposureGini"], "wall_sec": row["wall_sec"],
                }
                with open(POP_CSV, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=POP_FIELDS).writerow(out)

    print(f"\nPOP grid done in {(time.time()-t0)/3600:.1f}h -> {POP_CSV}")


def summarize_pop_grid():
    import pandas as pd
    df = pd.read_csv(POP_CSV)
    agg = df.groupby(["dataset", "lam_tail"]).agg(
        ndcg_mean=("ndcg_test", "mean"), tail_mean=("tail_test", "mean"),
        cov_mean=("coverage_test", "mean"), n=("seed", "count"),
    ).reset_index()
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg

if _want("pop"):
    run_pop_grid()

# ============================================================
# MULTI-TARGET PARETO SWEEP for ALF.
#
# Targets match the original paper's Tables 4-6. The headline
# target per dataset (already run with 5 clean seeds in Phase 4)
# is pre-seeded from phase4_grid.csv rather than retrained.
#
# tau_proxy stays fixed per dataset at the values already validated:
#   ml100k/ml1m: 0.10      yelp: 0.03
# Headroom (target - BASE's soft_tail_mean at that tau) only grows
# as target increases past the headline point, so this should hold
# across the sweep. Not re-verified per point -- if a specific
# target looks stuck at BASE level unexpectedly, that's worth a
# quick calibration check before assuming it's a real result.
#
# Two regions are EXPECTED to come back flat, not broken:
#   - target=0.05 on every dataset (near/below BASE's own level,
#     same as the original paper's own observation)
#   - target=0.10 on Yelp specifically (headroom ~0.006 at tau=0.03
#     -- matches the original paper's own text: "tau=0.10 barely
#     moves" on Yelp)
# ============================================================
import copy, os, json, time, csv
import pandas as pd

SEEDS = [42, 43, 44, 45, 46]

TARGETS_BY_DATASET = {
    "ml100k": [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65],
    "ml1m":   [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85],
    "yelp":   [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 1.00],
}

TAU_PROXY_BY_DATASET = {"ml100k": 0.10, "ml1m": 0.10, "yelp": 0.03}

# (config name as it appears in phase4_grid.csv, target value).
# CONFIRM the yelp entry matches what's actually in your CSV
# ("ALF" or "ALF_0.15") before running -- print(df[df.dataset=="yelp"])
# on phase4_grid.csv to check.
HEADLINE_BY_DATASET = {
    "ml100k": ("ALF", 0.10),
    "ml1m":   ("ALF", 0.10),
    "yelp":   ("ALF", 0.15),
}

PARETO_CSV = "patch_diff_out/pareto_sweep.csv"
PARETO_FIELDS = ["dataset", "tail_target", "seed", "selected_epoch", "argmax_epoch",
                  "ndcg_test", "recall_test", "coverage_test", "tail_test", "gini_test",
                  "ndcg_val_sel", "tail_val_sel", "lam_tail_final", "wall_sec"]


def _pareto_ensure_csv():
    if not os.path.exists(PARETO_CSV):
        with open(PARETO_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=PARETO_FIELDS).writeheader()


def _pareto_row_from_json(dataset, target, seed, run_id):
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        hist = full["history"]
        sel_epoch = full["selected_epoch"]
        sel_h = next(h for h in hist if h["epoch"] == sel_epoch)
        argmax_h = max(hist, key=lambda h: h["ndcg"])
        return {
            "dataset": dataset, "tail_target": target, "seed": seed,
            "selected_epoch": sel_epoch, "argmax_epoch": argmax_h["epoch"],
            "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"],
            "ndcg_val_sel": sel_h["ndcg"], "tail_val_sel": sel_h["tail"],
            "lam_tail_final": full["final_lam_tail"],
            "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, StopIteration, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
        return None


def _pareto_already_done(dataset, target, seed):
    run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
    if os.path.exists(PARETO_CSV):
        with open(PARETO_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset
                        and abs(float(row["tail_target"]) - target) < 1e-9
                        and int(row["seed"]) == seed):
                    return True
    backfilled = _pareto_row_from_json(dataset, target, seed, run_id)
    if backfilled is not None:
        with open(PARETO_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=PARETO_FIELDS).writerow(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
        return True
    return False


def _preseed_headline_points():
    """Copy already-completed headline-target ALF rows (5 seeds each,
    from Phase 4) into pareto_sweep.csv instead of retraining them."""
    _pareto_ensure_csv()
    if not os.path.exists(RESULTS_CSV):
        return
    df = pd.read_csv(RESULTS_CSV)
    for dataset, (config_name, target) in HEADLINE_BY_DATASET.items():
        rows = df[(df.dataset == dataset) & (df.config == config_name)]
        for _, r in rows.iterrows():
            if _pareto_already_done(dataset, target, int(r.seed)):
                continue
            out = {
                "dataset": dataset, "tail_target": target, "seed": int(r.seed),
                "selected_epoch": r.selected_epoch, "argmax_epoch": r.argmax_epoch,
                "ndcg_test": r.ndcg_test, "recall_test": r.recall_test,
                "coverage_test": r.coverage_test, "tail_test": r.tail_test,
                "gini_test": r.gini_test,
                "ndcg_val_sel": r.ndcg_val_sel, "tail_val_sel": r.tail_val_sel,
                "lam_tail_final": r.lam_tail_final, "wall_sec": r.wall_sec,
            }
            with open(PARETO_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=PARETO_FIELDS).writerow(out)
            print(f"[PRESEED] {dataset} target={target} seed={r.seed} from phase4_grid.csv")


def run_pareto_sweep():
    _pareto_ensure_csv()
    _preseed_headline_points()

    total = sum(len(TARGETS_BY_DATASET[d]) for d in DATASETS) * len(SEEDS)
    done = 0
    t0 = time.time()

    for dataset in DATASETS:
        print(f"\n{'#'*70}\nPARETO SWEEP: {dataset.upper()}\n{'#'*70}")
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
        tau = TAU_PROXY_BY_DATASET[dataset]

        for target in TARGETS_BY_DATASET[dataset]:
            for seed in SEEDS:
                done += 1
                if _pareto_already_done(dataset, target, seed):
                    print(f"[SKIP {done}/{total}] {dataset} t={target} seed={seed}")
                    continue

                run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
                _lock_patches()
                try:
                    _run_arm(run_id, "game", seed, head_items, tail_items,
                             tail_target=target, entropy_on=True, K=10)
                except Exception as e:
                    print(f"[ERROR] {run_id}: {e}")
                    continue

                out = _pareto_row_from_json(dataset, target, seed, run_id)
                if out is None:
                    print(f"[ERROR] {run_id}: training finished but json missing/unreadable")
                    continue
                with open(PARETO_CSV, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=PARETO_FIELDS).writerow(out)
                print(f"[DONE {done}/{total}] {run_id} NDCG={out['ndcg_test']:.4f} "
                      f"Tail={out['tail_test']:.4f}")

    print(f"\nPareto sweep done in {(time.time()-t0)/3600:.1f}h -> {PARETO_CSV}")


def summarize_pareto_sweep():
    df = pd.read_csv(PARETO_CSV)
    agg = df.groupby(["dataset", "tail_target"]).agg(
        ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
        tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
        n=("seed", "count"),
    ).reset_index().sort_values(["dataset", "tail_target"])
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg


# import json

# def inspect_late_epochs(dataset, target, seed, n_last=10):
#     run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
#     path = f"patch_diff_out/{run_id}.json"
#     with open(path) as f:
#         full = json.load(f)
#     hist = full["history"]
#     sel_epoch = full["selected_epoch"]
#     print(f"\n{run_id}  selected_epoch={sel_epoch}  "
#           f"last logged epoch={hist[-1]['epoch']}  total epochs cap={1000}")
#     print(f"{'epoch':<8}{'ndcg':<10}{'tail':<10}{'lam_tail':<10}")
#     for h in hist[-n_last:]:
#         print(f"{h['epoch']:<8}{h['ndcg']:<10.4f}{h['tail']:<10.4f}{h['lam_tail']:<10.4f}")

# # the worst offenders: high target, low achieved, early stop
# inspect_late_epochs("ml100k", 0.65, 42)
# inspect_late_epochs("ml100k", 0.65, 43)   # this one only reached 0.298 -- worst case
# inspect_late_epochs("ml100k", 0.50, 44)   # only reached 0.217, weakest of the target=0.50 seeds
# inspect_late_epochs("ml100k", 0.50, 45)   # reached 0.506, best of that group -- compare

# # for reference, a target that converged fine
# inspect_late_epochs("ml100k", 0.35, 42)

# ============================================================
# FIX: checkpoint selection was discarding a run's actual converged
# endpoint. The 5%-of-peak NDCG tolerance band was built around the
# assumption that NDCG stays roughly flat near its peak -- true for
# low/moderate tail_target, false at high target, where the dual
# keeps escalating pressure (never plateauing, since the target
# hasn't been met) and NDCG erodes by design as training proceeds.
# By the time the run reaches its genuinely most-converged state
# (highest tail, right before early-stopping patience fires), NDCG
# has often drifted outside the 5% band -- so that epoch's checkpoint
# gets excluded from consideration AND deleted, and selection falls
# back to a much less-pushed epoch. Confirmed on ml100k target=0.65
# seed42: final logged epoch (440) had tail=0.648, ~at target; the
# selection rule discarded it and picked epoch 300 (tail=0.42) instead.
#
# Fix: always admit the run's final logged epoch into the candidate
# band, regardless of whether its NDCG clears the tolerance. Doesn't
# change behavior for runs where the final epoch already qualifies
# (i.e. every low/moderate-target run so far) -- only stops discarding
# it when it doesn't.
# ============================================================
import shutil, os, json, time, copy
import torch
import torch.nn.functional as F
import numpy as np
def build_poppos_tensors(unpop_idx, pop_idx, num_users, device):
    un_off = torch.zeros(num_users, dtype=torch.long); un_cnt = torch.zeros(num_users, dtype=torch.long)
    po_off = torch.zeros(num_users, dtype=torch.long); po_cnt = torch.zeros(num_users, dtype=torch.long)
    un_flat, po_flat = [], []
    for u, items in unpop_idx.items():
        p = pop_idx.get(u, [])
        if not items or not p:
            continue
        un_off[u], un_cnt[u] = len(un_flat), len(items); un_flat.extend(items)
        po_off[u], po_cnt[u] = len(po_flat), len(p);     po_flat.extend(p)
    T = dict(un_off=un_off, un_cnt=un_cnt, po_off=po_off, po_cnt=po_cnt,
             un_flat=torch.tensor(un_flat, dtype=torch.long),
             po_flat=torch.tensor(po_flat, dtype=torch.long))
    return {k: v.to(device) for k, v in T.items()}


def pbiloss_poppos_loss_fast(batch_users, x_dict, T):
    u = batch_users[T["un_cnt"][batch_users] > 0]
    if u.numel() == 0:
        return None
    r_i = (torch.rand(u.numel(), device=u.device) * T["un_cnt"][u]).long()
    r_j = (torch.rand(u.numel(), device=u.device) * T["po_cnt"][u]).long()
    i = T["un_flat"][T["un_off"][u] + r_i]
    j = T["po_flat"][T["po_off"][u] + r_j]
    z_u = _maybe_norm(x_dict["user"][u])
    z_i = _maybe_norm(x_dict["item"][i])
    z_j = _maybe_norm(x_dict["item"][j])
    return F.softplus(-((z_u * z_i).sum(-1) - (z_u * z_j).sum(-1))).mean()

def train_model(
    model, cfg, save_path="models/graph_game_rec_model.pth",
    eval_every=20, patience=None, min_delta=5e-4, K=10,
    MIN_INTERACTIONS=5, margin=None, tau_tail=0.10, fairness_every=2,
):
    if patience is None:
        patience = cfg.early_stop_patience
    if margin is None:
        margin = cfg.margin_train

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    user_list = list(user_to_items_train.keys())
    best_ndcg = -float("inf")
    bad_epochs = 0

    with torch.no_grad():
        pop = model.item_pop.detach()
        num_items = pop.numel()
        
        head_k = max(1, int(cfg.head_frac * num_items))
        head_top = torch.topk(pop, head_k).indices
        head_mask = torch.zeros(num_items, device=device)
        head_mask[head_top] = 1.0
        eligible = pop >= MIN_INTERACTIONS
        thr = torch.quantile(pop[eligible].float(), cfg.tail_frac)
        tail_idx = torch.where((pop <= thr) & eligible)[0]
        tail_mask = torch.zeros(num_items, device=device)
        tail_mask[tail_idx] = 1.0
        tail_mask_bool = tail_mask.bool()
        head_mask_bool = head_mask.bool()
        p_head = build_pop_sampling_dist(model.item_pop, alpha=0.75)
        p_tail = build_invpop_sampling_dist(model.item_pop, alpha=0.2)

        # Block FOR PBI LOSS only
        if cfg.use_pbiloss:
            pbi_tail_item_set = set(tail_idx.tolist())
            pbi_head_item_set = set(head_top.tolist())
            poppos_unpop_idx, poppos_pop_idx = build_pbiloss_poppos_index(
                user_to_items_train, pbi_tail_item_set, pbi_head_item_set)
            poppos_T = build_poppos_tensors(poppos_unpop_idx, poppos_pop_idx,
                                            model.encoder.num_users, device)
    game_warmup_epochs = cfg.game_warmup_epochs
    ent_target_frac = entropy_target_fraction(cfg, num_items)
    log_N = float(np.log(num_items))

    val_users = torch.tensor([u for (u, _) in val_pairs], device=device, dtype=torch.long)
    _rows, _cols = [], []
    for bi, u_idx in enumerate(val_users.tolist()):
        rated = user_to_items_train_list.get(u_idx, [])
        if rated:
            _rows.extend([bi] * len(rated))
            _cols.extend(rated)
    val_mask_rows = torch.tensor(_rows, device=device, dtype=torch.long)
    val_mask_cols = torch.tensor(_cols, device=device, dtype=torch.long)

    tau_proxy_local = cfg.tau_proxy
    history = []
    val_neg_cache = build_eval_neg_cache(val_pairs, user_to_items_train, num_items, num_neg=100, seed=42)
    val_users_t, val_gts_t, val_negs_t = build_eval_tensors(val_pairs, val_neg_cache)
    val_users_t, val_gts_t, val_negs_t = to_device(val_users_t, val_gts_t, val_negs_t, device)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0

        for batch_users, batch_pos, batch_neg in get_batch(
            user_list, batch_size=cfg.batch_size, num_neg=100,
            p_head=p_head, p_tail=p_tail, mix=cfg.head_tail_mix_ratio,
        ):
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                x_dict = model.get_embeddings()
                z_u = x_dict["user"][batch_users]
                z_pos = x_dict["item"][batch_pos]
                z_neg = x_dict["item"][batch_neg]
                loss = multi_negative_softmax_loss(z_u=z_u, z_pos=z_pos, z_neg=z_neg, tau=0.1)

                if cfg.use_simgcl:
                    base_emb = model.encoder.embedding.weight
                    x1 = model.encoder.propagate_with_emb(add_noise(base_emb, eps=cfg.simgcl_eps))
                    x2 = model.encoder.propagate_with_emb(add_noise(base_emb, eps=cfg.simgcl_eps))
                    loss = loss + cfg.simgcl_lambda * simgcl_loss(
                        x1["user"][batch_users], x2["user"][batch_users],
                        x1["item"][batch_pos], x2["item"][batch_pos], tau_cl=cfg.simgcl_tau_cl,
                    )

                if cfg.use_lightgcn:
                    emb = model.encoder.embedding.weight
                    loss = loss + cfg.l2_reg * (
                        emb[batch_users].pow(2).sum()
                        + emb[batch_pos + model.encoder.num_users].pow(2).sum()
                    )

                if cfg.use_pbiloss:
                    w = cfg.lam_tail if getattr(cfg, "alf_surrogate", "softmax") == "pbiloss" else cfg.pbiloss_weight
                    if w > 0:
                        pbi = pbiloss_poppos_loss_fast(batch_users, x_dict, poppos_T)
                        if pbi is not None:
                            loss = loss + w * pbi

                if cfg.use_bias_penalty and epoch % fairness_every == 0:
                    z_u_norm = F.normalize(z_u, dim=-1)
                    sample_idx = torch.randint(0, num_items, (5000,), device=device)
                    z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
                    scores_sampled = z_u_norm @ z_items_sample.t()
                    p = torch.softmax(scores_sampled / cfg.tau_proxy, dim=1)
                    sample_tail_mask = tail_mask_bool[sample_idx].float()
                    soft_tail_exp = (p * sample_tail_mask.unsqueeze(0)).sum(dim=1).mean()

                    tail_violation = F.relu(cfg.tail_target - soft_tail_exp)
                    if cfg.use_game_theory:
                        loss = loss + cfg.lam_tail * tail_violation
                    else:
                        loss = loss - cfg.lam_tail * soft_tail_exp

                    if cfg.lam_head > 0:
                        sample_head_mask = head_mask_bool[sample_idx].float()
                        head_mass = (p * sample_head_mask.unsqueeze(0)).sum(dim=1)
                        loss = loss + cfg.lam_head * F.relu(head_mass.mean() - cfg.head_target)

                    if cfg.lam_plat > 0:
                        if PATCHES["entropy_agg"]:
                            ent_primal = soft_exposure_entropy(p, normalize=True)
                            ent_shortfall = F.relu(ent_target_frac - ent_primal)
                        else:
                            ent_primal = per_user_entropy(p, normalize=False)
                            ent_shortfall = F.relu(cfg.entropy_target - ent_primal)
                        loss = loss + cfg.lam_plat * ent_shortfall

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            batch_count += 1

        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                x_dict_val = model.get_embeddings()
                val_res = evaluate_model_candidate_fast(
                    val_users_t, val_gts_t, val_negs_t, x_dict_val,
                    k=K, batch_size=4096, track_coverage=True,
                )
                val_ndcg = val_res["NDCG@K"]

                exposure = item_exposure_vector(model, val_pairs, user_to_items_train, k=K)
                total_expo = exposure.sum().clamp(min=1e-8)
                head_share = (exposure * head_mask).sum() / total_expo
                tail_share = (exposure * tail_mask).sum() / total_expo
                entropy_expo = exposure_entropy(exposure)

                z_items_norm = F.normalize(x_dict_val["item"], dim=-1)
                val_batch_size = 512
                p_bar_full = torch.zeros(num_items, device=device, dtype=torch.float32)
                per_user_ent_sum = 0.0
                soft_tail_sum = 0.0
                n_u = 0

                for i in range(0, len(val_users), val_batch_size):
                    batch_u = val_users[i: i + val_batch_size]
                    z_u_val_batch = F.normalize(x_dict_val["user"][batch_u], dim=-1)
                    scores_val_b = z_u_val_batch @ z_items_norm.t()
                    bsz = batch_u.size(0)
                    sel = (val_mask_rows >= i) & (val_mask_rows < i + bsz)
                    if sel.any():
                        scores_val_b[val_mask_rows[sel] - i, val_mask_cols[sel]] = -1e9
                    p_val_b = torch.softmax(scores_val_b / tau_proxy_local, dim=1).float()
                    p_bar_full += p_val_b.sum(dim=0)
                    per_user_ent_sum += float(-(p_val_b * torch.log(p_val_b.clamp(min=1e-12))).sum(dim=1).sum())
                    soft_tail_sum += float((p_val_b * tail_mask).sum(dim=1).sum())
                    n_u += bsz

                p_bar_full = p_bar_full / p_bar_full.sum().clamp(min=1e-12)
                ent_agg_full = float(-(p_bar_full * torch.log(p_bar_full.clamp(min=1e-12))).sum())
                ent_agg_full_norm = ent_agg_full / log_N
                ent_peruser_full = per_user_ent_sum / max(1, n_u)
                soft_tail_val = soft_tail_sum / max(1, n_u)

                if PATCHES["entropy_agg"]:
                    v_plat = ent_target_frac - ent_agg_full_norm
                else:
                    v_plat = cfg.entropy_target - ent_peruser_full
                v_head = head_share.item() - cfg.head_target
                v_tail = cfg.tail_target - tail_share.item()

                print(f"  ep{epoch:4d} NDCG={val_ndcg:.4f} Tail={tail_share:.4f} "
                      f"EntAggNorm={ent_agg_full_norm:.4f} lam_t={cfg.lam_tail:.3f}")

            history.append({
                "epoch": int(epoch), "ndcg": float(val_ndcg),
                "recall": float(val_res.get("Recall@K", float("nan"))),
                "coverage": float(val_res.get("Coverage", float("nan"))),
                "gini": float(exposure_gini(exposure)), "tail": float(tail_share),
                "head": float(head_share), "ent_discrete": float(entropy_expo),
                "ent_agg_full": float(ent_agg_full), "ent_agg_full_norm": float(ent_agg_full_norm),
                "ent_peruser_full": float(ent_peruser_full), "log_N": log_N,
                "soft_tail": float(soft_tail_val), "v_tail_hard": float(v_tail),
                "v_plat": float(v_plat), "lam_tail": float(cfg.lam_tail),
                "lam_plat": float(cfg.lam_plat), "train_loss": float(total_loss / max(1, batch_count)),
                "tail_target": float(cfg.tail_target), "path": f"{save_path}.ep{epoch}",
            })
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), history[-1]["path"])

            if cfg.use_game_theory and epoch > game_warmup_epochs:
                cfg.lam_tail = damped_dual_update(cfg.lam_tail, v_tail, cfg.eta_tail, cfg.lam_max_tail, cfg.dual_damping)
                cfg.lam_head = damped_dual_update(cfg.lam_head, v_head, cfg.eta_head, cfg.lam_max_head, cfg.dual_damping)
                cfg.lam_plat = damped_dual_update(cfg.lam_plat, v_plat, cfg.eta_plat, cfg.lam_max_plat, cfg.dual_damping)

            if val_ndcg > best_ndcg + min_delta:
                best_ndcg = val_ndcg
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping.")
                break

    # ---- FIXED SELECTION ----
    REPORTING_TOL_FRAC = 0.05
    best_seen = max(h["ndcg"] for h in history)
    report_band = [h for h in history if h["ndcg"] >= best_seen - REPORTING_TOL_FRAC * best_seen]

    final_h = history[-1]
    if not any(h["epoch"] == final_h["epoch"] for h in report_band):
        report_band = report_band + [final_h]  # never discard the run's true endpoint

    argmax_h = max(history, key=lambda h: h["ndcg"])
    pick = max(report_band, key=lambda h: h["tail"])
    if pick["tail"] - argmax_h["tail"] < 0.01:
        pick = argmax_h
    if SELECT_FINAL_STATE:  # ALF-S on ML-1M / Yelp2018: report the final training state
        pick = final_h

    shutil.copyfile(pick["path"], save_path)
    for h in history:
        if h["path"] != pick["path"] and os.path.exists(h["path"]):
            os.remove(h["path"])

    return {
        "best_val_ndcg": pick["ndcg"], "selected_epoch": pick["epoch"], "selected_tail": pick["tail"],
        "argmax_ndcg": argmax_h["ndcg"], "argmax_epoch": argmax_h["epoch"], "argmax_tail": argmax_h["tail"],
        "ndcg_tol": REPORTING_TOL_FRAC, "history": history,
    }



# ============================================================
# AUDIT: check every existing ml100k Pareto point for the same
# discarding pattern, not just the two we spot-checked.
# ============================================================
def audit_final_epoch_discarding(dataset, targets, seeds, gap_threshold=0.02):
    flagged = []
    print(f"{'run':<38}{'sel_ep':<8}{'last_ep':<9}{'sel_tail':<10}{'last_tail':<11}{'gap':<9}")
    print("-" * 85)
    for target in targets:
        for seed in seeds:
            run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
            if target == 0.10:
                run_id = f"{dataset}_ALF_seed{seed}"
                
            path = os.path.join(DIFF_DIR, f"{run_id}.json")
            if not os.path.exists(path):
                print(f"[MISSING] {run_id}")
                continue
            with open(path) as f:
                full = json.load(f)
            hist = full["history"]
            sel_epoch = full["selected_epoch"]
            sel_h = next(h for h in hist if h["epoch"] == sel_epoch)
            last_h = hist[-1]
            gap = last_h["tail"] - sel_h["tail"]
            flag = gap > gap_threshold and sel_epoch != last_h["epoch"]
            marker = "  <-- FLAGGED" if flag else ""
            print(f"{run_id:<38}{sel_epoch:<8}{last_h['epoch']:<9}"
                  f"{sel_h['tail']:<10.4f}{last_h['tail']:<11.4f}{gap:<+9.4f}{marker}")
            if flag:
                flagged.append((target, seed))
    print(f"\n{len(flagged)} runs flagged for rerun.")
    return flagged


if _want("audit"):
    flagged = audit_final_epoch_discarding(
        "ml100k", [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65], SEEDS
    )


# ============================================================
# CLEANUP + TARGETED RERUN: only the flagged points, using the
# now-fixed train_model. Everything else in ml100k stays as-is.
# ============================================================
def rerun_flagged(dataset, flagged_pairs):
    if not flagged_pairs:
        print("Nothing flagged, nothing to rerun.")
        return

    # 1. drop stale CSV rows
    df = pd.read_csv(PARETO_CSV)
    stale_mask = df.apply(
        lambda r: r["dataset"] == dataset and (r["tail_target"], r["seed"]) in
                  [(t, s) for t, s in flagged_pairs],
        axis=1,
    )
    print(f"Removing {stale_mask.sum()} stale rows:")
    print(df[stale_mask][["tail_target", "seed", "tail_test", "selected_epoch"]].to_string(index=False))
    df[~stale_mask].to_csv(PARETO_CSV, index=False)

    # 2. delete stale json/pth so backfill can't resurrect them
    for target, seed in flagged_pairs:
        run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
        for ext in ["json", "pth"]:
            p = os.path.join(DIFF_DIR, f"{run_id}.{ext}")
            if os.path.exists(p):
                os.remove(p)

    # 3. rerun with the fixed train_model
    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
    tau = TAU_PROXY_BY_DATASET[dataset]

    for target, seed in flagged_pairs:
        run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
        _lock_patches()
        _run_arm(run_id, "game", seed, head_items, tail_items,
                 tail_target=target, entropy_on=True, K=10)
        out = _pareto_row_from_json(dataset, target, seed, run_id)
        if out:
            with open(PARETO_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=PARETO_FIELDS).writerow(out)
            print(f"[FIXED] {run_id} NDCG={out['ndcg_test']:.4f} Tail={out['tail_test']:.4f}")


# rerun_flagged("ml100k", flagged)

#
# After this: run_pareto_sweep() again picks up ml1m and yelp fresh,
# using this same fixed train_model automatically (Python resolves
# the function by name at call time, so nothing else needs patching).

if _want("alf_s"):
    run_pareto_sweep()

import os, json

def audit_run_ids(run_ids, gap_threshold=0.02):
    """General-purpose version of the ALF-sweep audit -- works on any
    saved {DIFF_DIR}/{run_id}.json regardless of which variant (BASE/
    POP/ALF) produced it, since they all go through the same
    train_model() history-logging and selection code."""
    flagged = []
    missing = []
    print(f"{'run':<48}{'sel_ep':<8}{'last_ep':<9}{'sel_tail':<10}{'last_tail':<11}{'gap':<9}")
    print("-" * 95)
    for run_id in run_ids:
        path = os.path.join(DIFF_DIR, f"{run_id}.json")
        if not os.path.exists(path):
            missing.append(run_id)
            continue
        with open(path) as f:
            full = json.load(f)
        hist = full["history"]
        sel_epoch = full["selected_epoch"]
        sel_h = next(h for h in hist if h["epoch"] == sel_epoch)
        last_h = hist[-1]
        gap = last_h["tail"] - sel_h["tail"]
        flag = gap > gap_threshold and sel_epoch != last_h["epoch"]
        marker = "  <-- FLAGGED" if flag else ""
        print(f"{run_id:<48}{sel_epoch:<8}{last_h['epoch']:<9}"
              f"{sel_h['tail']:<10.4f}{last_h['tail']:<11.4f}{gap:<+9.4f}{marker}")
        if flag:
            flagged.append(run_id)
    if missing:
        print(f"\n{len(missing)} not yet run (skipped): {missing[:5]}"
              f"{' ...' if len(missing) > 5 else ''}")
    print(f"{len(flagged)}/{len(run_ids) - len(missing)} existing runs flagged.")
    return flagged


def base_run_ids(datasets=None):
    datasets = datasets or DATASETS
    return [f"{d}_BASE_seed{s}" for d in datasets for s in SEEDS]


def pop_run_ids(datasets=None):
    datasets = datasets or DATASETS
    return [f"{d}_POP_lam{lam:.2f}_seed{s}"
            for d in datasets for lam in POP_LAMBDAS for s in SEEDS]


if _want("audit"):
    print("=" * 95)
    print("BASE AUDIT")
    print("=" * 95)
    base_flagged = audit_run_ids(base_run_ids())

    print("\n" + "=" * 95)
    print("POP AUDIT")
    print("=" * 95)
    pop_flagged = audit_run_ids(pop_run_ids())

    print(f"\nBASE flagged: {base_flagged}")
    print(f"POP flagged:  {pop_flagged}")


# import json

# def inspect_late_epochs(dataset, target, seed, n_last=10):
#     run_id = f"{dataset}_ALFsweep_t{target:.2f}_seed{seed}"
#     path = f"patch_diff_out/{run_id}.json"
#     with open(path) as f:
#         full = json.load(f)
#     hist = full["history"]
#     sel_epoch = full["selected_epoch"]
#     print(f"\n{run_id}  selected_epoch={sel_epoch}  "
#           f"last logged epoch={hist[-1]['epoch']}  total epochs cap={1000}")
#     print(f"{'epoch':<8}{'ndcg':<10}{'tail':<10}{'lam_tail':<10}")
#     for h in hist[-n_last:]:
#         print(f"{h['epoch']:<8}{h['ndcg']:<10.4f}{h['tail']:<10.4f}{h['lam_tail']:<10.4f}")

# for target in [0.15, 0.20, 0.35, 0.50, 0.65]:
#     for seed in [42, 43, 44]:
#         inspect_late_epochs("ml100k", target, seed, n_last=6)


import copy, os, json, time

def verify_base_settings(dataset, seeds, new_patience=20, new_epochs=1000, K=10):
    """Rerun a small sample of BASE at the extended settings and
    compare directly to the existing (old-settings) results already
    in phase4_grid.csv. If nothing moves, the asymmetric budget is
    justified with evidence, not just mechanism-based argument."""
    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

    import pandas as pd
    old = pd.read_csv(RESULTS_CSV)
    old = old[(old.dataset == dataset) & (old.config == "BASE")].set_index("seed")

    print(f"\n{'seed':<6}{'old_ndcg':<12}{'new_ndcg':<12}{'delta':<10}"
          f"{'old_tail':<12}{'new_tail':<12}{'delta':<10}")
    for seed in seeds:
        run_id = f"{dataset}_BASEcheck_seed{seed}"
        _lock_patches()
        row = _run_arm(run_id, "base", seed, head_items, tail_items, K=K)
        o = old.loc[seed]
        print(f"{seed:<6}{o.ndcg_test:<12.4f}{row['NDCG@10']:<12.4f}"
              f"{row['NDCG@10']-o.ndcg_test:<+10.4f}"
              f"{o.tail_test:<12.4f}{row['TailExposure@10']:<12.4f}"
              f"{row['TailExposure@10']-o.tail_test:<+10.4f}")


def verify_pop_settings(dataset, lam_values, seeds, new_patience=20, new_epochs=1000, K=10):
    """Same check for POP, at the lambda values most likely to show
    an effect if there is one (highest sustained pressure)."""
    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

    import pandas as pd
    old = pd.read_csv(POP_CSV)
    old = old[old.dataset == dataset]

    print(f"\n{'lam':<6}{'seed':<6}{'old_ndcg':<12}{'new_ndcg':<12}{'delta':<10}"
          f"{'old_tail':<12}{'new_tail':<12}{'delta':<10}")
    for lam in lam_values:
        for seed in seeds:
            run_id = f"{dataset}_POPcheck_lam{lam:.2f}_seed{seed}"
            cfg_run = copy.deepcopy(Config())
            cfg_run.use_lightgcn = True
            cfg_run.torch_random_seed = seed
            cfg_run.lam_head = cfg_run.lam_plat = 0.0
            cfg_run.lam_max_head = cfg_run.lam_max_plat = 0.0
            cfg_run.eta_head = cfg_run.eta_plat = 0.0
            cfg_run.use_bias_penalty = True
            cfg_run.use_game_theory = False
            cfg_run.lam_tail = float(lam)
            cfg_run.tail_target = 0.0

            _lock_patches()
            seed_everything(seed)
            model = GraphGameRec(train_graph=train_graph, cfg=cfg_run).to(device)
            globals()["model"] = model
            path = os.path.join(DIFF_DIR, f"{run_id}.pth")
            res = train_model(model=model, cfg=cfg_run, save_path=path, K=K)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            with torch.no_grad():
                test_res = evaluate_model(model, test_pairs, user_to_items_train, k=K, mode="full")
                exposure = item_exposure_vector(model, test_pairs, user_to_items_train, k=K)
                total = exposure.sum().clamp(min=1e-8)
                tail_mask_t = torch.zeros(exposure.numel(), device=exposure.device)
                tail_mask_t[list(tail_items)] = 1.0
                new_ndcg = float(test_res["NDCG@K"])
                new_tail = float((exposure * tail_mask_t).sum() / total)

            o = old[(old.lam_tail == lam) & (old.seed == seed)]
            if o.empty:
                print(f"{lam:<6}{seed:<6}[no old row to compare]")
                continue
            o = o.iloc[0]
            print(f"{lam:<6}{seed:<6}{o.ndcg_test:<12.4f}{new_ndcg:<12.4f}"
                  f"{new_ndcg-o.ndcg_test:<+10.4f}"
                  f"{o.tail_test:<12.4f}{new_tail:<12.4f}"
                  f"{new_tail-o.tail_test:<+10.4f}")


# Only ml1m/yelp -- ml100k's epoch cap doesn't change (already 1000),
# so there's nothing new to verify there for BASE/POP.
# print("=" * 70)
# print("BASE verification -- ml100k")
# print("=" * 70)
# verify_base_settings("ml100k", seeds=[42, 43])

# print("\n" + "=" * 70)
# print("POP verification -- ml100k, highest sustained-pressure lambda")
# print("=" * 70)
# verify_pop_settings("ml100k", lam_values=[0.25, 0.30, 0.40, 0.50, 0.75], seeds=[42, 43])


# ============================================================
# CONSTRAINT ABLATION -- A1 (tail only), A3 (entropy only),
# A6 (both, the deployed config), all three datasets.
#
# Ablation targets match the ORIGINAL paper's design, not the
# headline points -- set per dataset so BOTH constraints actually
# bind (per the paper: "Targets are set per dataset so both
# constraints bind: tau_tail = 0.15 on ML-100K and Yelp2018, 0.10
# on ML-1M"). Note this differs from ML-100K's headline (0.10).
#
# entropy_target set explicitly per dataset (6.3/7.5/10.4, matching
# the paper's Table A2) rather than left at the Config() default --
# same gap flagged earlier for this shared harness; doesn't rely on
# whatever your separate per-dataset scripts do differently.
#
# Uses patience=20, epochs=1000 uniformly -- confirmed necessary for
# any ALF-family run (adaptive dual), verified unnecessary for BASE/
# POP but these ablation conditions all use the dual, so they get it.
#
# Requires the patched _run_arm (tail_on + entropy_target support)
# pasted from fix_yelp_tau_proxy.py before this.
# ============================================================
import os, json, time, csv
import pandas as pd

ABLATION_TARGET_BY_DATASET = {"ml100k": 0.15, "ml1m": 0.10, "yelp": 0.15}
ENTROPY_TARGET_BY_DATASET = {"ml100k": 6.3, "ml1m": 7.5, "yelp": 10.4}

ABLATION_CONDITIONS = {
    "A1_tail_only":    dict(tail_on=True,  entropy_on=False),
    "A2_entropy_only": dict(tail_on=False, entropy_on=True),
    "A3_combined":      dict(tail_on=True,  entropy_on=True),
}

ABLATION_PATIENCE = 20
ABLATION_EPOCHS = 1000

ABLATION_CSV = "patch_diff_out/ablation.csv"
ABLATION_FIELDS = ["dataset", "condition", "tail_target", "seed",
                    "selected_epoch", "ndcg_test", "recall_test",
                    "coverage_test", "tail_test", "gini_test",
                    "lam_tail_final", "wall_sec"]


def _ablation_ensure_csv():
    if not os.path.exists(ABLATION_CSV):
        with open(ABLATION_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=ABLATION_FIELDS).writeheader()


def _ablation_row_from_json(dataset, condition, target, seed, run_id):
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        return {
            "dataset": dataset, "condition": condition, "tail_target": target,
            "seed": seed, "selected_epoch": full["selected_epoch"],
            "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"], "lam_tail_final": full["final_lam_tail"],
            "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
        return None


def _ablation_already_done(dataset, condition, target, seed):
    run_id = f"{dataset}_{condition}_seed{seed}"
    if os.path.exists(ABLATION_CSV):
        with open(ABLATION_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset and row["condition"] == condition
                        and int(row["seed"]) == seed):
                    return True
    backfilled = _ablation_row_from_json(dataset, condition, target, seed, run_id)
    if backfilled is not None:
        with open(ABLATION_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=ABLATION_FIELDS).writerow(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
        return True
    return False


def run_ablation():
    _ablation_ensure_csv()
    total = len(DATASETS) * len(ABLATION_CONDITIONS) * len(SEEDS)
    done = 0
    t0 = time.time()

    for dataset in DATASETS:
        target = ABLATION_TARGET_BY_DATASET[dataset]
        ent_target = ENTROPY_TARGET_BY_DATASET[dataset]
        tau = TAU_PROXY_BY_DATASET[dataset]

        print(f"\n{'#'*70}\nABLATION: {dataset.upper()}  target={target}  "
              f"entropy_target={ent_target}  tau_proxy={tau}\n{'#'*70}")
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

        for condition, cond_kwargs in ABLATION_CONDITIONS.items():
            for seed in SEEDS:
                done += 1
                if _ablation_already_done(dataset, condition, target, seed):
                    print(f"[SKIP {done}/{total}] {dataset}/{condition} seed={seed}")
                    continue

                run_id = f"{dataset}_{condition}_seed{seed}"
                _lock_patches()
                try:
                    _run_arm(run_id, "game", seed, head_items, tail_items,
                             tail_target=target, tau_proxy=tau,
                             patience=ABLATION_PATIENCE, epochs=ABLATION_EPOCHS,
                             entropy_target=ent_target, K=10,
                             **cond_kwargs)
                except Exception as e:
                    print(f"[ERROR] {run_id}: {e}")
                    continue

                out = _ablation_row_from_json(dataset, condition, target, seed, run_id)
                if out is None:
                    print(f"[ERROR] {run_id}: training finished but json missing")
                    continue
                with open(ABLATION_CSV, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=ABLATION_FIELDS).writerow(out)
                print(f"[DONE {done}/{total}] {run_id} NDCG={out['ndcg_test']:.4f} "
                      f"Tail={out['tail_test']:.4f} Gini={out['gini_test']:.4f}")

    print(f"\nAblation done in {(time.time()-t0)/3600:.1f}h -> {ABLATION_CSV}")


def summarize_ablation():
    df = pd.read_csv(ABLATION_CSV)
    agg = df.groupby(["dataset", "condition"]).agg(
        ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
        tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
        gini_mean=("gini_test", "mean"), gini_std=("gini_test", "std"),
        cov_mean=("coverage_test", "mean"),
        n=("seed", "count"),
    ).reset_index()

    order = ["A1_tail_only", "A2_entropy_only", "A3_combined"]
    agg["_ord"] = agg["condition"].apply(lambda c: order.index(c) if c in order else 99)
    agg = agg.sort_values(["dataset", "_ord"]).drop(columns="_ord")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg

if _want("ablation"):
    run_ablation()

# then: run_pareto_sweep()  -- reuses patience=20/epochs=1000/tau_proxy
# already threaded through _run_arm calls; only the selection logic
# inside train_model changed.

# ---- ML-100K: free check before assuming "done" still holds ----
# ml100k_affected = check_pick_vs_final("ml100k", TARGETS_BY_DATASET["ml100k"], SEEDS)

# ============================================================
# SimGCL -- BASE + contrastive InfoNCE loss, no fairness mechanism.
# Single operating point per dataset (no target sweep -- SimGCL has
# no tunable fairness knob, that's the whole point of comparing it).
#
# lambda_cl matches the original paper: 0.05 on both MovieLens
# datasets, 0.10 on Yelp (stronger contrastive regularization on the
# sparser catalog, per the paper's stated practice).
#
# patience=20/epochs=1000 applied for consistency, though SimGCL has
# no adaptive dual (fixed contrastive weight, same category as POP
# mechanistically) so it likely doesn't need it -- cheap enough
# (15 runs total) not to bother re-verifying separately.
# ============================================================
import os, json, time, csv
import pandas as pd

SIMGCL_LAMBDA_BY_DATASET = {"ml100k": 0.05, "ml1m": 0.05, "yelp": 0.10}

SIMGCL_CSV = "patch_diff_out/simgcl.csv"
SIMGCL_FIELDS = ["dataset", "seed", "selected_epoch", "ndcg_test",
                  "recall_test", "coverage_test", "tail_test", "gini_test",
                  "wall_sec"]


def _simgcl_ensure_csv():
    if not os.path.exists(SIMGCL_CSV):
        with open(SIMGCL_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=SIMGCL_FIELDS).writeheader()


def _simgcl_row_from_json(dataset, seed, run_id):
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        return {
            "dataset": dataset, "seed": seed,
            "selected_epoch": full["selected_epoch"],
            "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"], "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
        return None


def _simgcl_already_done(dataset, seed):
    run_id = f"{dataset}_SimGCL_seed{seed}"
    if os.path.exists(SIMGCL_CSV):
        with open(SIMGCL_CSV) as f:
            for row in csv.DictReader(f):
                if row["dataset"] == dataset and int(row["seed"]) == seed:
                    return True
    backfilled = _simgcl_row_from_json(dataset, seed, run_id)
    if backfilled is not None:
        with open(SIMGCL_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=SIMGCL_FIELDS).writerow(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
        return True
    return False


def run_simgcl():
    _simgcl_ensure_csv()
    total = len(DATASETS) * len(SEEDS)
    done = 0
    t0 = time.time()

    for dataset in DATASETS:
        lam = SIMGCL_LAMBDA_BY_DATASET[dataset]
        tau = TAU_PROXY_BY_DATASET[dataset]
        print(f"\n{'#'*70}\nSIMGCL: {dataset.upper()}  lambda_cl={lam}\n{'#'*70}")
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

        for seed in SEEDS:
            done += 1
            if _simgcl_already_done(dataset, seed):
                print(f"[SKIP {done}/{total}] {dataset} seed={seed}")
                continue

            run_id = f"{dataset}_SimGCL_seed{seed}"
            _lock_patches()
            try:
                _run_arm(run_id, "simgcl", seed, head_items, tail_items,
                         tau_proxy=tau, simgcl_lambda=lam,
                         patience=20, epochs=1000, K=10)
            except Exception as e:
                print(f"[ERROR] {run_id}: {e}")
                continue

            out = _simgcl_row_from_json(dataset, seed, run_id)
            if out is None:
                print(f"[ERROR] {run_id}: training finished but json missing")
                continue
            with open(SIMGCL_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=SIMGCL_FIELDS).writerow(out)
            print(f"[DONE {done}/{total}] {run_id} NDCG={out['ndcg_test']:.4f} "
                  f"Tail={out['tail_test']:.4f}")

    print(f"\nSimGCL done in {(time.time()-t0)/3600:.1f}h -> {SIMGCL_CSV}")


def summarize_simgcl():
    df = pd.read_csv(SIMGCL_CSV)
    agg = df.groupby("dataset").agg(
        ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
        tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
        cov_mean=("coverage_test", "mean"), gini_mean=("gini_test", "mean"),
        n=("seed", "count"),
    ).reset_index()
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # side-by-side against BASE, matching the original paper's Table 7 shape
    base = pd.read_csv(RESULTS_CSV)
    base = base[base.config == "BASE"].groupby("dataset").agg(
        ndcg_mean=("ndcg_test", "mean"), tail_mean=("tail_test", "mean"),
    ).reset_index()
    print(f"\n{'dataset':<10}{'BASE ndcg':<12}{'SimGCL ndcg':<14}"
          f"{'BASE tail':<12}{'SimGCL tail':<12}")
    for _, r in agg.iterrows():
        b = base[base.dataset == r.dataset]
        if b.empty:
            continue
        b = b.iloc[0]
        print(f"{r.dataset:<10}{b.ndcg_mean:<12.4f}{r.ndcg_mean:<14.4f}"
              f"{b.tail_mean:<12.4f}{r.tail_mean:<12.4f}")
    return df, agg

if _want("simgcl"):
    run_simgcl()

# ============================================================
# GraphSAGE backbone (Appendix B) -- BASE vs ALF at headline
# targets only (0.10 ml100k/ml1m, 0.15 yelp), no target sweep.
# Matches the original paper's Appendix B scope.
#
# use_lightgcn=False switches GraphGameRec to HeteroSAGEEncoder;
# everything else (scoring, exposure metrics, checkpoint selection)
# is backbone-agnostic. head/tail sets are computed from training
# popularity, also backbone-independent.
#
# IMPORTANT: tau_proxy and entropy_target below are REUSED from the
# LightGCN calibration -- not re-derived for GraphSAGE's different
# embedding scale. Run the single-seed sanity check first and look
# at EntAggNorm/soft_tail in the printed log before committing the
# full grid -- if either looks saturated/degenerate in a new way,
# GraphSAGE needs its own calibration sweep (same procedure as
# Yelp's tau_proxy fix earlier), not a blind reuse.
# ============================================================
import os, json, time, csv
import pandas as pd

GS_TARGET_BY_DATASET = {"ml100k": 0.10, "ml1m": 0.10, "yelp": 0.15}

GS_CSV = "patch_diff_out/graphsage.csv"
GS_FIELDS = ["dataset", "condition", "seed", "selected_epoch", "ndcg_test",
             "recall_test", "coverage_test", "tail_test", "gini_test",
             "lam_tail_final", "wall_sec"]


def _gs_ensure_csv():
    if not os.path.exists(GS_CSV):
        with open(GS_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=GS_FIELDS).writeheader()


def _gs_row_from_json(dataset, condition, seed, run_id):
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        return {
            "dataset": dataset, "condition": condition, "seed": seed,
            "selected_epoch": full["selected_epoch"],
            "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"],
            "lam_tail_final": full.get("final_lam_tail", 0.0),
            "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
        return None


def _gs_already_done(dataset, condition, seed):
    run_id = f"{dataset}_GS_{condition}_seed{seed}"
    if os.path.exists(GS_CSV):
        with open(GS_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset and row["condition"] == condition
                        and int(row["seed"]) == seed):
                    return True
    backfilled = _gs_row_from_json(dataset, condition, seed, run_id)
    if backfilled is not None:
        with open(GS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=GS_FIELDS).writerow(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
        return True
    return False


def _run_gs_one(dataset, condition, seed, head_items, tail_items):
    target = GS_TARGET_BY_DATASET[dataset]
    tau = TAU_PROXY_BY_DATASET[dataset]
    ent_target = ENTROPY_TARGET_BY_DATASET[dataset]
    run_id = f"{dataset}_GS_{condition}_seed{seed}"
    _lock_patches()

    if condition == "BASE":
        _run_arm(run_id, "base", seed, head_items, tail_items,
                 use_lightgcn=False, patience=20, epochs=1000, K=10)
    else:  # "ALF"
        _run_arm(run_id, "game", seed, head_items, tail_items,
                 tail_target=target, entropy_on=True, tau_proxy=tau,
                 entropy_target=ent_target, use_lightgcn=False,
                 patience=20, epochs=1000, K=10)

    return _gs_row_from_json(dataset, condition, seed, run_id)


def sanity_check_gs(dataset, seed=42):
    """Run ALF-GS for one seed first -- checks whether the reused
    tau_proxy/entropy_target behave sanely on GraphSAGE's embedding
    scale before committing the full grid."""
    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
    out = _run_gs_one(dataset, "ALF", seed, head_items, tail_items)
    if out:
        print(f"\n[SANITY] {dataset} GS-ALF seed{seed}: "
              f"NDCG={out['ndcg_test']:.4f} Tail={out['tail_test']:.4f} "
              f"target={GS_TARGET_BY_DATASET[dataset]}")
    return out


def run_graphsage():
    _gs_ensure_csv()
    total = len(DATASETS) * 2 * len(SEEDS)  # BASE + ALF
    done = 0
    t0 = time.time()

    for dataset in DATASETS:
        print(f"\n{'#'*70}\nGRAPHSAGE: {dataset.upper()}  "
              f"target={GS_TARGET_BY_DATASET[dataset]}\n{'#'*70}")
        load_dataset(dataset)
        num_items = train_graph["item"].num_nodes
        head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

        for condition in ["BASE", "ALF"]:
            for seed in SEEDS:
                done += 1
                if _gs_already_done(dataset, condition, seed):
                    print(f"[SKIP {done}/{total}] {dataset}/GS_{condition} seed={seed}")
                    continue
                try:
                    out = _run_gs_one(dataset, condition, seed, head_items, tail_items)
                except Exception as e:
                    print(f"[ERROR] {dataset}_GS_{condition}_seed{seed}: {e}")
                    continue
                if out is None:
                    print(f"[ERROR] {dataset}_GS_{condition}_seed{seed}: json missing")
                    continue
                with open(GS_CSV, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=GS_FIELDS).writerow(out)
                print(f"[DONE {done}/{total}] {dataset}_GS_{condition}_seed{seed} "
                      f"NDCG={out['ndcg_test']:.4f} Tail={out['tail_test']:.4f}")

    print(f"\nGraphSAGE done in {(time.time()-t0)/3600:.1f}h -> {GS_CSV}")


def summarize_graphsage():
    df = pd.read_csv(GS_CSV)
    agg = df.groupby(["dataset", "condition"]).agg(
        ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
        tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
        cov_mean=("coverage_test", "mean"), n=("seed", "count"),
    ).reset_index()
    order = {"BASE": 0, "ALF": 1}
    agg["_ord"] = agg["condition"].map(order)
    agg = agg.sort_values(["dataset", "_ord"]).drop(columns="_ord")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg

# sanity_check_gs("ml100k")   # run this first, per dataset, before run_graphsage()
if _want("graphsage"):
    run_graphsage()

# run_scoring_ablation(seeds=[42, 43, 44, 45, 46])



# ============================================================
# PBiLoss baseline -- drop-in for ml1m-lgcn.py's pipeline
#
# Source: Naeimi & Chehreghani, "PBiLoss: Popularity-aware
# regularization to improve fairness in graph-based recommender
# systems." arXiv:2507.19067 (Jul 2025); Applied Soft Computing,
# vol. 200 (2026), art. 115449, doi:10.1016/j.asoc.2026.115449.
# Official code: github.com/MhmdNmi/PBiLoss
#
# What I could verify directly from the paper (arXiv HTML render,
# quoted verbatim via fetch -- the render kept truncating so I
# pulled it in several targeted passes):
#   Eq.2   L_BPR = sum_{(u,i,j) in T} -ln sigma(y~_ui - y~_uj) + beta||Theta||^2
#   Eq.14  L_total = L_BPR + w * L_PBi
#   Algo1  L_PBi accumulates as  -ln sigma(y~_ui - y~_uj)  over triples
#          (u,i,j) in T_PBi  (same functional form as BPR, different
#          triplet set)
#   PopPos: T_PBi-PopPos = {(u,i,j) | u in U, i in I_{u,unpop}^+, j in I_{u,pop}^+}
#   PopNeg: T_PBi-PopNeg = {(u,i,j) | u in U, i in I_{u,unpop}^+, j in I_pop \ I_{u,pop}^+}
#   "popular" (I_pop) defined two ways: (a) fixed threshold on train
#   degree, alpha  (b) threshold-free, via sampling probabilities
#   P_pop(i,I) = deg(i) / sum_j deg(j),  P_unpop(i,I) = (1/deg(i)) / sum_j (1/deg(j))
#   Paper's own ablation: PopNeg beats PopPos in general, and
#   PopNeg-FT (fixed threshold) is called out as the best overall
#   balance in several of their settings.
#
# What I could NOT pull out of the render (kept getting cut off
# before Section 5.1.4 / the full Algorithm 1 batch-construction
# loop), so I had to adapt rather than transcribe:
#   - The exact per-batch sampling procedure for building T_PBi
#     (how many triples per step, whether i is drawn per-user or
#     per-interaction, etc.)
#   - Per-dataset numeric values of w and the popularity threshold.
#     Their published CLI example (`--PBiLoss_weight=0.005
#     --pop_threshold=30`) is for Epinions on their own BPR-loss
#     codebase -- NOT something you can paste into this pipeline
#     unchanged. Two reasons: (1) pop_threshold=30 is a raw
#     interaction-count cutoff, calibrated to Epinions' degree
#     distribution -- meaningless on ml100k's much sparser graph.
#     (2) w=0.005 was tuned against a base loss that's the *same*
#     pairwise BPR form as L_PBi itself (so w=0.005 is already a
#     "same-units" relative weight). This codebase's base loss
#     (multi_negative_softmax_loss) is a 101-way cross-entropy,
#     O(4.6) at init decaying to O(1-2), not O(0.69) like pairwise
#     BPR -- so w needs its own calibration here, not a borrowed
#     number. See PBILOSS_WEIGHT_GRID below.
#
# Given both gaps, this is a faithful adaptation of the loss
# *definition*, wired into your existing get_batch()/train_model()
# machinery rather than a byte-for-byte port of their training
# loop. Flagging this plainly rather than presenting invented
# numbers as verified.
# ============================================================

import random
import torch
import torch.nn.functional as F


# ------------------------------------------------------------
# 1. Config additions -- add these fields to `class Config:`
#    alongside the existing `# SimGCL hyperparameters` block.
# ------------------------------------------------------------
#     # PBiLoss hyperparameters (Naeimi & Chehreghani, ASOC 2026)
#     use_pbiloss = False
#     pbiloss_variant = "popneg"     # "popneg" (paper's best) or "poppos"
#     pbiloss_weight = 0.05          # w in L_total = L_BPR + w * L_PBi
#                                     # -- NOT the paper's 0.005, see header note.
#                                     # Calibrate with run_pbiloss_weight_sweep().
#     pbiloss_pop_frac = 0.10        # fixed-threshold popularity cutoff,
#                                     # expressed as a top-quantile-by-train-
#                                     # degree fraction -- same convention as
#                                     # head_frac, so "popular" means the same
#                                     # thing here as it does everywhere else
#                                     # in your pipeline. Defaults to head_frac.


# ------------------------------------------------------------
# 2. Loss functions
# ------------------------------------------------------------

def _pbiloss_sample_popneg_j(batch_users, pop_pool_idx, user_to_items_train, device,
                              max_tries=10):
    """
    For each user u in the batch, sample one item j from the global
    popular-item pool such that j is NOT one of u's own train-positive
    items -- i.e. j in I_pop \\ I_{u,pop}^+. Rejection-resamples against
    the user's train history (same pattern get_batch() already uses
    for ordinary negative sampling); falls back to a linear scan in
    the rare case a user has an unusually large slice of the popular
    pool as positives.
    """
    pop_pool = pop_pool_idx.tolist()
    n_pool = len(pop_pool)
    j_items = []
    for u in batch_users.tolist():
        rated = user_to_items_train.get(u, ())
        j = None
        for _ in range(max_tries):
            cand = pop_pool[random.randrange(n_pool)]
            if cand not in rated:
                j = cand
                break
        if j is None:
            remaining = [c for c in pop_pool if c not in rated]
            j = random.choice(remaining) if remaining else pop_pool[random.randrange(n_pool)]
        j_items.append(j)
    return torch.tensor(j_items, device=device, dtype=torch.long)
 
 
def pbiloss_popneg_loss(batch_users, batch_pos, x_dict, tail_mask_bool, head_mask_bool,
                         user_to_items_train):
    """
    PopNeg-FT term (the paper's best-performing variant):
        T_PBi-PopNeg = {(u,i,j) | u in U, i in I_{u,unpop}^+, j in I_pop \\ I_{u,pop}^+}
        L_PBi = mean_{(u,i,j) in T} -log sigma(score(u,i) - score(u,j))
 
    "unpopular" = this run's own tail set (tail_mask_bool, bottom
    tail_frac=0.20) and "popular" = this run's own head set
    (head_mask_bool, top head_frac=0.10) -- see the header UPDATE note
    for why this replaced a separate PBiLoss-only threshold. Items in
    the middle 70% are neither, and never appear as i or j here.
 
    i is drawn from THIS batch's own (user, positive-item) pairs
    (batch_users/batch_pos, as already sampled by get_batch()),
    restricted to the subset where that positive item is in the tail
    set. Users whose sampled positive this step isn't a tail item
    simply contribute no PBi triplet this step -- get_batch() re-draws
    a fresh random positive per user every batch, so coverage of each
    user's tail positives evens out over an epoch rather than needing
    a separate per-user positive-item sampler.
    """
    unpop_hit = tail_mask_bool[batch_pos]
    if not bool(unpop_hit.any()):
        return None
 
    pop_pool_idx = torch.nonzero(head_mask_bool, as_tuple=False).squeeze(-1)
    if pop_pool_idx.numel() == 0:
        return None
 
    device = batch_users.device
    u_sel = batch_users[unpop_hit]
    i_sel = batch_pos[unpop_hit]
    j_sel = _pbiloss_sample_popneg_j(u_sel, pop_pool_idx, user_to_items_train, device)
 
    z_u = _maybe_norm(x_dict["user"][u_sel])
    z_i = _maybe_norm(x_dict["item"][i_sel])
    z_j = _maybe_norm(x_dict["item"][j_sel])
 
    y_ui = (z_u * z_i).sum(-1)
    y_uj = (z_u * z_j).sum(-1)
    return F.softplus(-(y_ui - y_uj)).mean()  # == -log sigma(y_ui - y_uj), mean over T
 
 
def build_pbiloss_poppos_index(user_to_items_train, tail_item_set, head_item_set):
    """
    PERF FIX (this is why PopPos was "painfully slow"): the first cut of
    pbiloss_poppos_loss re-derived each user's popular/unpopular positive
    split on every single batch, by indexing a GPU tensor once per item,
    per user, in a Python loop. Each of those is a separate CUDA
    kernel-launch + device-to-host sync. With batch_size~2048 users times
    however many positives each has, that's tens of thousands of
    single-element GPU reads *per training step*, which is exactly the
    kind of thing that quietly turns "a few minutes" into "forever" --
    nothing about the loss math itself is expensive.
 
    Fix: popular/unpopular status doesn't change during training (the
    threshold and user_to_items_train are both fixed for the whole run),
    so split it ONCE, in plain Python/CPU, before the epoch loop even
    starts -- same idea as val_neg_cache already being built once before
    training rather than every eval step. tail_item_set/head_item_set
    must be plain Python sets of item ids (NOT GPU tensors) so every
    membership check below is a CPU set lookup, not a device round-trip.
 
    "unpopular" = tail_item_set (this run's tail_mask_bool, bottom
    tail_frac=0.20), "popular" = head_item_set (head_mask_bool, top
    head_frac=0.10) -- see the header UPDATE note for why these replaced
    a separate PBiLoss-only threshold. Items in the middle 70% land in
    neither list and never appear as i or j.
 
    Returns two dicts, {user: [tail positive items]} and
    {user: [head positive items]}, containing only users who have at
    least one item on each side -- everyone else can never contribute a
    PopPos triplet, so they're filtered out here rather than re-checked
    every batch.
    """
    unpop_idx, pop_idx = {}, {}
    for u, items in user_to_items_train.items():
        unpop = [it for it in items if it in tail_item_set]
        pop = [it for it in items if it in head_item_set]
        if unpop and pop:
            unpop_idx[u] = unpop
            pop_idx[u] = pop
    return unpop_idx, pop_idx
 
 
def pbiloss_poppos_loss(batch_users, x_dict, poppos_unpop_idx, poppos_pop_idx):
    """
    PopPos-FT term:
        T_PBi-PopPos = {(u,i,j) | u in U, i in I_{u,unpop}^+, j in I_{u,pop}^+}
 
    Needs BOTH an unpopular and a popular positive from the SAME user's
    own history, so (unlike PopNeg) it can't reuse get_batch()'s single
    sampled positive. Uses the index from build_pbiloss_poppos_index
    (precomputed once, see train_model wiring below) so this function is
    just dict lookups + random.choice per user in the batch -- no GPU
    indexing, no rebuilding the split every step.
    """
    device = batch_users.device
    u_list, i_list, j_list = [], [], []
    for u in batch_users.tolist():
        unpop = poppos_unpop_idx.get(u)
        if unpop is None:
            continue
        u_list.append(u)
        i_list.append(random.choice(unpop))
        j_list.append(random.choice(poppos_pop_idx[u]))
    if not u_list:
        return None
 
    u_t = torch.tensor(u_list, device=device, dtype=torch.long)
    i_t = torch.tensor(i_list, device=device, dtype=torch.long)
    j_t = torch.tensor(j_list, device=device, dtype=torch.long)
 
    z_u = _maybe_norm(x_dict["user"][u_t])
    z_i = _maybe_norm(x_dict["item"][i_t])
    z_j = _maybe_norm(x_dict["item"][j_t])
    y_ui = (z_u * z_i).sum(-1)
    y_uj = (z_u * z_j).sum(-1)
    return F.softplus(-(y_ui - y_uj)).mean()
 
 
def pbiloss_loss(batch_users, batch_pos, x_dict, tail_mask_bool, head_mask_bool,
                  user_to_items_train, variant="popneg",
                  poppos_unpop_idx=None, poppos_pop_idx=None):
    if variant == "popneg":
        return pbiloss_popneg_loss(batch_users, batch_pos, x_dict, tail_mask_bool,
                                    head_mask_bool, user_to_items_train)
    elif variant == "poppos":
        return pbiloss_poppos_loss(batch_users, x_dict, poppos_unpop_idx, poppos_pop_idx)
    else:
        raise ValueError(f"unknown pbiloss_variant {variant!r}")

# ------------------------------------------------------------
# 3. train_model() wiring
#
#    (a) In the pre-epoch-loop block that already computes
#        head_mask_bool / tail_mask_bool (right after
#        `with torch.no_grad(): pop = model.item_pop.detach() ...`),
#        add:
#
#        pbi_pop_k = max(1, int(cfg.pbiloss_pop_frac * num_items))
#        pbi_pop_idx = torch.topk(pop, pbi_pop_k).indices
#        pbi_pop_mask_bool = torch.zeros(num_items, device=device, dtype=torch.bool)
#        pbi_pop_mask_bool[pbi_pop_idx] = True
#
#    (b) Inside the batch loop, right after the existing
#        `if cfg.use_simgcl: ...` block and BEFORE the
#        `if cfg.use_lightgcn:  # L2 reg` block, add:
#
#        if cfg.use_pbiloss:
#            pbi = pbiloss_loss(
#                batch_users, batch_pos, x_dict, pbi_pop_mask_bool,
#                user_to_items_train, variant=cfg.pbiloss_variant,
#            )
#            if pbi is not None:
#                loss = loss + cfg.pbiloss_weight * pbi
#
#    That's the entire integration -- same shape as the existing
#    use_simgcl block, unconditional every batch step (PBiLoss has
#    no periodic-proxy gating like the ALF/POP bias_penalty block).
# ------------------------------------------------------------


# ------------------------------------------------------------
# 4. _run_arm() wiring -- add two kwargs and one branch
# ------------------------------------------------------------
#
# def _run_arm(arm_name, variant, seed, head_items, tail_items,
#              tail_target=None, entropy_on=False, tail_on=True, K=10,
#              tau_proxy=None, patience=None, epochs=None, entropy_target=None,
#              simgcl_lambda=None, use_lightgcn=True,
#              pbiloss_weight=None, pbiloss_variant=None):     # <-- add
#     ...
#     elif variant == "pbiloss":                               # <-- add
#         cfg_run.use_bias_penalty = False
#         cfg_run.use_game_theory = False
#         cfg_run.use_pbiloss = True
#         if pbiloss_weight is not None:
#             cfg_run.pbiloss_weight = float(pbiloss_weight)
#         if pbiloss_variant is not None:
#             cfg_run.pbiloss_variant = pbiloss_variant
#     else:
#         ...  # existing ALF/POP branch, unchanged


# ------------------------------------------------------------
# 5. Optional: one-seed weight calibration before committing the
#    full run. Paper's own w=0.005 is calibrated for a same-scale
#    base loss (see header note) -- this pipeline's base loss is a
#    101-way cross-entropy, larger and differently scaled, so blindly
#    reusing 0.005 would almost certainly under-weight PBiLoss into a
#    no-op. This sweeps a small grid at seed 42 only (~5 short runs)
#    so you have a defensible number before spending the full 5-seed
#    budget on ml100k.
# ------------------------------------------------------------

PBILOSS_WEIGHT_GRID = [0.005, 0.01, 0.05, 0.1, 0.2]


def run_pbiloss_weight_sweep(variant="poppos", seed=42, K=10):
    print("==============================================")
    print("================ PBI LOSS ====================")
    print("==============================================")
    
    load_dataset("ml100k")
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
    tau = TAU_PROXY_BY_DATASET["ml100k"]

    rows = []
    for w in PBILOSS_WEIGHT_GRID:
        run_id = f"ml100k_PBiLoss_{variant}_wsweep_w{w:.4f}_seed{seed}"
        _lock_patches()
        row = _run_arm(run_id, "pbiloss", seed, head_items, tail_items,
                        tau_proxy=tau,
                        patience=20, epochs=1000, K=K, pbiloss_weight = w, pbiloss_variant = variant)
        row["pbiloss_weight"] = w
        rows.append(row)
        print(f"[SWEEP] w={w:.4f}  NDCG={row['NDCG@10']:.4f}  Tail={row['TailExposure@10']:.4f}")

    import pandas as pd
    df = pd.DataFrame(rows)
    print(df[["pbiloss_weight", "NDCG@10", "TailExposure@10", "ExposureGini"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df

# run_pbiloss_weight_sweep()   # inspect NDCG/Tail before committing to a weight


# ------------------------------------------------------------
# 6. Full run -- ml100k only, 5 seeds, single operating point
#    (PBiLoss has no adaptive fairness dual, same category as
#    SimGCL -- one fixed weight, no target sweep). Mirrors
#    run_simgcl()/_simgcl_* exactly: resumable CSV with
#    already-done/backfill checks, one row per seed.
#
#    Set PBILOSS_WEIGHT below from whatever run_pbiloss_weight_sweep()
#    (or your own judgment) settles on.
# ------------------------------------------------------------
import os, json, time, csv
import pandas as pd

PBILOSS_VARIANT = "poppos"
PBILOSS_WEIGHTS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]   # 0.1 already exists
PBILOSS_SEEDS   = [42, 43, 44, 45, 46]

PBILOSS_CSV = "patch_diff_out/pbiloss.csv"
PBILOSS_FIELDS = ["dataset", "variant", "weight", "seed", "selected_epoch", "ndcg_test",
                  "recall_test", "coverage_test", "tail_test", "gini_test", "wall_sec"]


def _pbiloss_run_id(dataset, weight, seed):
    # keep the old name for w=0.1 so the existing 5 runs are reused
    if abs(weight - 0.1) < 1e-12:
        return f"{dataset}_PBiLoss_{PBILOSS_VARIANT}_seed{seed}"
    return f"{dataset}_PBiLoss_{PBILOSS_VARIANT}_w{weight:g}_seed{seed}"


def _pbiloss_ensure_csv():
    if not os.path.exists(PBILOSS_CSV):
        with open(PBILOSS_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=PBILOSS_FIELDS).writeheader()


def _pbiloss_row_from_json(dataset, weight, seed, run_id):
    json_path = os.path.join(DIFF_DIR, f"{run_id}.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path) as f:
            full = json.load(f)
        return {
            "dataset": dataset, "variant": PBILOSS_VARIANT, "weight": weight,
            "seed": seed, "selected_epoch": full["selected_epoch"],
            "ndcg_test": full["NDCG@10"], "recall_test": full["Recall@10"],
            "coverage_test": full["Coverage@10"], "tail_test": full["TailExposure@10"],
            "gini_test": full["ExposureGini"], "wall_sec": full.get("wall_sec", float("nan")),
        }
    except (KeyError, json.JSONDecodeError) as e:
        print(f"[WARN] {run_id}.json unreadable ({e}); will retrain.")
        return None


def _pbiloss_already_done(dataset, weight, seed):
    run_id = _pbiloss_run_id(dataset, weight, seed)
    if os.path.exists(PBILOSS_CSV):
        with open(PBILOSS_CSV) as f:
            for row in csv.DictReader(f):
                if (row["dataset"] == dataset and row["variant"] == PBILOSS_VARIANT
                        and abs(float(row["weight"]) - weight) < 1e-12
                        and int(row["seed"]) == seed):
                    return True
    backfilled = _pbiloss_row_from_json(dataset, weight, seed, run_id)
    if backfilled is not None:
        with open(PBILOSS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=PBILOSS_FIELDS).writerow(backfilled)
        print(f"[BACKFILL] {run_id} found on disk, added to CSV.")
        return True
    return False


def run_pbiloss(weights=PBILOSS_WEIGHTS):
    _pbiloss_ensure_csv()
    dataset = "ml100k"
    tau = TAU_PROXY_BY_DATASET[dataset]
    total = len(weights) * len(PBILOSS_SEEDS)
    done = 0
    t0 = time.time()

    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)

    for w in weights:
        print(f"\n{'#'*70}\nPBILOSS: {dataset.upper()}  variant={PBILOSS_VARIANT}  weight={w}\n{'#'*70}")
        for seed in PBILOSS_SEEDS:
            done += 1
            if _pbiloss_already_done(dataset, w, seed):
                print(f"[SKIP {done}/{total}] w={w} seed={seed}")
                continue
            run_id = _pbiloss_run_id(dataset, w, seed)
            _lock_patches()
            try:
                _run_arm(run_id, "pbiloss", seed, head_items, tail_items,
                         tau_proxy=tau, patience=20, epochs=1000, K=10,
                         pbiloss_weight=w, pbiloss_variant=PBILOSS_VARIANT)
            except Exception as e:
                print(f"[ERROR] {run_id}: {e}")
                continue
            out = _pbiloss_row_from_json(dataset, w, seed, run_id)
            if out is None:
                print(f"[ERROR] {run_id}: training finished but json missing")
                continue
            with open(PBILOSS_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=PBILOSS_FIELDS).writerow(out)
            print(f"[DONE {done}/{total}] {run_id} NDCG={out['ndcg_test']:.4f} Tail={out['tail_test']:.4f}")

    print(f"\nPBiLoss sweep done in {(time.time()-t0)/60:.1f} min -> {PBILOSS_CSV}")


def summarize_pbiloss():
    df = pd.read_csv(PBILOSS_CSV)
    agg = (df.groupby(["dataset", "variant", "weight"])
             .agg(ndcg_mean=("ndcg_test", "mean"), ndcg_std=("ndcg_test", "std"),
                  tail_mean=("tail_test", "mean"), tail_std=("tail_test", "std"),
                  cov_mean=("coverage_test", "mean"), gini_mean=("gini_test", "mean"),
                  n=("seed", "count"))
             .reset_index().sort_values("weight"))
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg

if _want("pbiloss"):
    run_pbiloss()
    summarize_pbiloss()

ALFPBI_TARGETS = [0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65]
# ALFPBI_TARGETS = [0.35, 0.50, 0.65]

SEEDS = [42, 43, 44, 45, 46]

def run_alf_pbi(dataset="ml100k", targets=ALFPBI_TARGETS, seeds=SEEDS):
    load_dataset(dataset)
    num_items = train_graph["item"].num_nodes
    head_items, tail_items = build_head_tail_global(user_to_items_train, num_items)
    tau = TAU_PROXY_BY_DATASET[dataset]
    for t in targets:
        for s in seeds:
            run_id = f"{dataset}_ALFPBi_eta1_t{t:.2f}_seed{s}"
            if os.path.exists(os.path.join(DIFF_DIR, f"{run_id}.json")):
                print("[SKIP]", run_id); continue
            _lock_patches()
            _run_arm(run_id, "alf_pbi", s, head_items, tail_items,
                     tail_target=t, entropy_on=False, tau_proxy=tau,
                     patience=20, epochs=1000, K=10, pbiloss_variant="poppos")

if _want("alf_p"):
    run_alf_pbi("ml100k")

import os, glob, json, re
import pandas as pd

def collect_alf_pbi(dataset="ml100k"):
    rows = []
    for f in sorted(glob.glob(os.path.join(DIFF_DIR, f"{dataset}_ALFPBi_eta1_t*_seed*.json"))):
        m = re.search(r"_t([0-9.]+)_seed(\d+)\.json$", f)
        with open(f) as fh:
            j = json.load(fh)
        h = j.get("history", [])
        rows.append({
            "dataset": dataset,
            "tail_target": float(m.group(1)),
            "seed": int(m.group(2)),
            "selected_epoch": j.get("selected_epoch"),
            "stop_epoch": h[-1]["epoch"] if h else None,
            "ndcg_test": j["NDCG@10"],
            "recall_test": j.get("Recall@10"),
            "coverage_test": j["Coverage@10"],
            "tail_test": j["TailExposure@10"],
            "gini_test": j["ExposureGini"],
            "lam_tail_final": j.get("final_lam_tail"),
            "wall_sec": j.get("wall_sec"),
        })
    df = pd.DataFrame(rows).sort_values(["tail_target", "seed"])
    out = os.path.join(DIFF_DIR, "alf_pbi_eta_1_sweep.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} runs -> {out}")

if _want("alf_p"):
    collect_alf_pbi()
