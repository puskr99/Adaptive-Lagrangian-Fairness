#!/home/dsai-st125098/puskar/myvenv/bin/python3

# --- CELL 1: Imports & Setup ---
# %pip install torch torch-geometric pandas numpy scikit-learn matplotlib seaborn tqdm transformers

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero, HeteroConv, LGConv
from torch_geometric.data import HeteroData
from torch_geometric.utils import remove_self_loops, add_self_loops
from torch_geometric.loader import DataLoader

import sys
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

import warnings
warnings.filterwarnings("ignore")

sns.set(style="whitegrid")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# In[61]:


class Config:
    dataset_name = "yelp2018"

    # Model
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 2
    dropout = 0.0        # ← LightGCN standard, no dropout

    # Training
    batch_size = 4096   # keep same
    lr = 2e-3            # ← was 2e-3 for SAGE, lower for LightGCN
    epochs = 700
    early_stop_patience = 10   # ← was 15, LightGCN converges slower
    weight_decay = 1e-4
    l2_reg = 1e-4        # ← LightGCN needs this, SAGE doesn't

    # Fairness
    head_frac = 0.10
    tail_frac = 0.20

    head_target = 0.30
    tail_target = 0.20
    entropy_target = 10.0

    # Dual variables
    lam_head = 0.0
    lam_tail = 0.0
    lam_plat = 0.0

    eta_tail = 0.05      # ← higher than SAGE's 0.05, LightGCN is more stable
    eta_head = 0.02
    eta_plat = 0.01

    lam_max_tail = 5.0   # ← higher than SAGE's 4.0
    lam_max_head = 2.0
    lam_max_plat = 1.5

    margin_train = 0.08

    # Proxy
    tau_proxy = 0.1
    proxy_scale_head = 2.5
    proxy_scale_tail = 80.5   # ← higher than SAGE's 4.0
    proxy_scale_plat = 0.5

    # Backbone
    use_lightgcn = False  # ← key difference
    use_bert = False
    use_attention = False
    use_intent = False

    # Dual control
    game_warmup_epochs = 60   # ← less warmup needed than SAGE
    dual_damping = 0.6

    num_tail_cand = 15

    use_paths = False
    path_weight_init = 0.01
    path_coeff = 0.05   # how much it affects (-) the loss
    path_margin = 0.05

    head_tail_mix_ratio = 0.65
    torch_random_seed = 42
    use_global_exposure = False
    global_expo_coeff = 0.07

cfg = Config()
torch.manual_seed(cfg.torch_random_seed)

import pandas as pd

def load_kgat_yelp2018(data_dir='./yelp2018'):

    # ── 1. Interactions ────────────────────────────────────
    def parse_interaction_file(path):
        rows = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                uid = int(parts[0])
                for iid in parts[1:]:
                    rows.append((uid, int(iid)))
        return rows

    train_rows = parse_interaction_file(f'{data_dir}/train.txt')
    test_rows  = parse_interaction_file(f'{data_dir}/test.txt')
    reviews_df = pd.DataFrame(train_rows + test_rows, columns=['user_id', 'item_id'])
    reviews_df['split'] = ['train'] * len(train_rows) + ['test'] * len(test_rows)

    # ── 2. KG files ────────────────────────────────────────
    relation_df = pd.read_csv(f'{data_dir}/relation_list.txt',
                              sep=r'\s+', header=0,
                              names=['freebase_id', 'remap_id'])

    kg_df = pd.read_csv(f'{data_dir}/kg_final.txt',
                        sep=r'\s+', header=None,
                        names=['head', 'relation', 'tail'])

    # ── 3. Category relation id = 2 ────────────────────────
    CATEGORY_RELATION_ID = 2

    # ── 4. Valid item ids from interactions ────────────────
    valid_items = set(reviews_df['item_id'].unique())

    # ── 5. Extract item → category edges ──────────────────
    # item entity remap_id == item_id (row index in item_list)
    item_cat_df = kg_df[
        (kg_df['relation'] == CATEGORY_RELATION_ID) &
        (kg_df['head'].isin(valid_items))          # head = item entity
    ][['head', 'tail']].copy()
    item_cat_df.columns = ['item_id', 'category_id']

    # remap category_ids to contiguous 0-based integers
    all_cat_ids   = sorted(item_cat_df['category_id'].unique())
    cat2idx       = {c: i for i, c in enumerate(all_cat_ids)}
    category_map  = {i: str(c) for i, c in enumerate(all_cat_ids)}  # idx → original_id

    item_cat_df['category_id'] = item_cat_df['category_id'].map(cat2idx)

    # item → list of category indices
    item_to_cats = item_cat_df.groupby('item_id')['category_id'].apply(list).to_dict()

    # ── 6. Items dataframe ─────────────────────────────────
    items_df = pd.DataFrame({'item_id': sorted(valid_items)})
    items_df['category_ids'] = items_df['item_id'].map(lambda x: item_to_cats.get(x, []))

    # ── 7. Stats ───────────────────────────────────────────
    n_users    = reviews_df['user_id'].nunique()
    n_items    = reviews_df['item_id'].nunique()
    n_interact = len(reviews_df)
    n_cats     = len(all_cat_ids)
    n_with_cat = items_df['category_ids'].apply(len).gt(0).sum()
    n_no_cat   = items_df['category_ids'].apply(len).eq(0).sum()
    avg_cats   = items_df['category_ids'].apply(len).mean()
    density    = n_interact / (n_users * n_items)

    print("="*50)
    print("KGAT Yelp2018 — Final Stats")
    print("="*50)
    print(f"  Users:              {n_users:>10,}")
    print(f"  Items:              {n_items:>10,}")
    print(f"  Interactions:       {n_interact:>10,}")
    print(f"    Train:            {(reviews_df['split']=='train').sum():>10,}")
    print(f"    Test:             {(reviews_df['split']=='test').sum():>10,}")
    print(f"  Categories:         {n_cats:>10,}")
    print(f"  Items with cats:    {n_with_cat:>10,}")
    print(f"  Items without cats: {n_no_cat:>10,}")
    print(f"  Avg cats/item:      {avg_cats:>10.2f}")
    print(f"  Density:            {density:.5f}")
    print("="*50)

    # sanity check
    print(f"\nSample item_to_cats: { {k: v for k, v in list(item_to_cats.items())[:5]} }")
    print(f"Sample category_map: { {k: v for k, v in list(category_map.items())[:5]} }")

    return reviews_df, items_df, category_map


reviews_df, items_df, category_map = load_kgat_yelp2018('./yelp2018')

ratings_df = reviews_df.copy()
movies_df = items_df.copy()
genre_map = category_map.copy()


# exit()


# In[63]:


print(ratings_df.columns)
ratings_df.head()


def random_train_val_test_split(df, seed=42):
    train_rows = []
    val_rows   = []
    test_rows  = []

    for _, u_df in df.groupby("user_id"):
        u_df = u_df.sample(frac=1, random_state=cfg.torch_random_seed)  # ← random shuffle instead of temporal sort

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
        pd.DataFrame(train_rows).reset_index(drop=True),
        pd.DataFrame(val_rows).reset_index(drop=True),
        pd.DataFrame(test_rows).reset_index(drop=True),
    )

train_ratings, val_ratings, test_ratings = random_train_val_test_split(ratings_df, seed=42)

# In[65]:


valid_item_ids = sorted(train_ratings["item_id"].unique())
item_id_map = {old: new for new, old in enumerate(valid_item_ids)}


# In[66]:


def remap_items_df(df):
    df = df[df["item_id"].isin(item_id_map)].copy()
    df["item_id"] = df["item_id"].map(item_id_map)
    return df

train_ratings = remap_items_df(train_ratings)
val_ratings   = remap_items_df(val_ratings)
test_ratings  = remap_items_df(test_ratings)


# In[67]:


movies_df = movies_df[movies_df["item_id"].isin(item_id_map)].copy()
movies_df["item_id"] = movies_df["item_id"].map(item_id_map)


# In[68]:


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


class TripartiteGraphBuilder:
    def __init__(self, ratings_df, movies_df, genre_map, train_ratings):
        self.ratings_df = ratings_df
        self.movies_df = movies_df
        self.train_ratings = train_ratings

        # -------------------------------
        # Normalize genre_map → {genre_str → category_id}
        # -------------------------------
        self.genre_map = genre_map if isinstance(genre_map, dict) else {}

        # Some pipelines have genre_map as ndarray; fix automatically
        if not isinstance(self.genre_map, dict):
            # Force dictionary assuming indexes = category ids
            self.genre_map = {
                k: int(v) for k, v in enumerate(genre_map.tolist())
            }

        # MovieLens genres are strings → normalize into list of genres
        # if isinstance(self.movies_df['genres'].iloc[0], str):
        #     self.movies_df['genres'] = self.movies_df['genres'].apply(
        #         lambda g: g.split('|') if isinstance(g, str) else []
        #     )

                    # Detect dataset format
        if 'genre_ids' in self.movies_df.columns:
            # Yelp / Amazon style (already numeric or list)
            self.mode = "pre_indexed"
        elif 'genres' in self.movies_df.columns:
            # MovieLens style (string → split)
            self.mode = "string_based"
            if isinstance(self.movies_df['genres'].iloc[0], str):
                self.movies_df['genres'] = self.movies_df['genres'].apply(
                    lambda g: g.split('|') if isinstance(g, str) else []
                )
        else:
            raise ValueError("No genre information found (expected 'genres' or 'genre_ids')")

        # -------------------------------
        # Create node ID sets
        # -------------------------------
        self.user_ids = sorted(train_ratings['user_id'].unique())
        self.item_ids = sorted(train_ratings['item_id'].unique())

        # Build categories dynamically from actual movies_df
        all_genres = set()

        if self.mode == "pre_indexed":
            for g_list in self.movies_df['genre_ids']:
                if isinstance(g_list, list):
                    all_genres.update(g_list)
        else:
            for g_list in self.movies_df['genres']:
                if isinstance(g_list, list):
                    all_genres.update(g_list)

        # for g_list in self.movies_df['genres']:
        #     if isinstance(g_list, list):
        #         all_genres.update(g_list)

        # Assign category IDs
        self.category_ids = sorted(all_genres)
        self.cat_to_idx = {g: idx for idx, g in enumerate(self.category_ids)}

        # ID maps
        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_to_idx = {i: idx for idx, i in enumerate(self.item_ids)}

    def build(self):
        data = HeteroData()

        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        num_categories = len(self.category_ids)

        # ======================================================
        # 1. Node initialization
        # ======================================================
        user_x, item_x, category_x = self.build_tripartite_features(
            train_ratings=self.train_ratings,
            movies_df=self.movies_df,
            category_ids=self.category_ids,
            item_ids=self.item_ids,
            user_ids=self.user_ids,
            cat_to_idx=self.cat_to_idx,
        )

        data["user"].x = user_x
        data["item"].x = item_x
        data["category"].x = category_x 

        # ======================================================
        # 2. USER–ITEM EDGES (TRAIN ONLY)
        # ======================================================
        ui_user = [self.user_to_idx[u] for u in self.train_ratings['user_id']]
        ui_item = [self.item_to_idx[i] for i in self.train_ratings['item_id']]

        edge_index = torch.tensor([ui_user, ui_item], dtype=torch.long)

        data['user','rates','item'].edge_index = edge_index

        if 'rating' in self.train_ratings.columns:
            ratings = self.train_ratings['rating'].values
        elif 'stars' in self.train_ratings.columns:
            ratings = self.train_ratings['stars'].values
        else:
            ratings = torch.ones(len(self.train_ratings))

        data['user','rates','item'].edge_attr = torch.tensor(ratings, dtype=torch.float).unsqueeze(1)

        # data['user','rates','item'].edge_attr = torch.tensor(
        #     self.train_ratings['rating'].values,
        #     dtype=torch.float
        # ).unsqueeze(1)

        data['item','rated_by','user'].edge_index = edge_index.flip(0)

        # ======================================================
        # 3. ITEM–CATEGORY EDGES (ROBUST)
        # ======================================================
        ic_edges = []

        for item_id in self.item_ids:
            idx_item = self.item_to_idx[item_id]

            # Get genres safely
            row = self.movies_df[self.movies_df['item_id'] == item_id]

            if row.empty:
                continue

            # genres = row.iloc[0]['genres']
            if self.mode == "pre_indexed":
                genres = row.iloc[0].get('genre_ids', [])
            else:
                genres = row.iloc[0].get('genres', [])
            if not isinstance(genres, list):
                continue

            for g in genres:
                if g not in self.cat_to_idx:
                    continue  # Skip unknown genres safely
                ic_edges.append([idx_item, self.cat_to_idx[g]])

        if ic_edges:
            ic = torch.tensor(ic_edges, dtype=torch.long).T
            data['item','belongs_to','category'].edge_index = ic
            data['category','contains','item'].edge_index = ic.flip(0)

        return data

    @staticmethod
    def build_tripartite_features(train_ratings, movies_df, category_ids, item_ids, user_ids, cat_to_idx):
        num_users = len(user_ids)
        num_items = len(item_ids)
        num_categories = len(category_ids)

        item_id_to_local = {iid: j for j, iid in enumerate(item_ids)}
        user_id_to_local = {uid: j for j, uid in enumerate(user_ids)}

        # ---------- item genre multi-hot ----------
        item_x = torch.zeros(num_items, num_categories, dtype=torch.float)

        for _, row in movies_df.iterrows():
            iid = row["item_id"]
            if iid not in item_id_to_local:
                continue
            j = item_id_to_local[iid]
            # genres = row["genres"]
            if "genre_ids" in row:
                genres = row["genre_ids"]
            else:
                genres = row["genres"]
                if isinstance(genres, str):
                    genres = genres.split("|")
            # if isinstance(genres, str):
            #     genres = genres.split("|")
            for g in genres:
                if g in cat_to_idx:
                    item_x[j, cat_to_idx[g]] = 1.0

        # add normalized popularity as 1 extra channel
        pop = torch.zeros(num_items, dtype=torch.float)
        for _, row in train_ratings.iterrows():
            iid = row["item_id"]
            if iid in item_id_to_local:
                pop[item_id_to_local[iid]] += 1.0
        pop_feat = torch.log1p(pop)
        pop_feat = pop_feat / pop_feat.max().clamp(min=1.0)

        item_x = torch.cat([item_x, pop_feat.unsqueeze(1)], dim=1)

        # ---------- category features: one-hot ----------
        category_x = torch.eye(num_categories, dtype=torch.float)

        # ---------- user features: average genre profile + activity ----------
        user_x = torch.zeros(num_users, num_categories, dtype=torch.float)
        user_deg = torch.zeros(num_users, dtype=torch.float)

        item_genre_only = item_x[:, :num_categories]

        for _, row in train_ratings.iterrows():
            uid = row["user_id"]
            iid = row["item_id"]
            if uid not in user_id_to_local or iid not in item_id_to_local:
                continue
            u = user_id_to_local[uid]
            i = item_id_to_local[iid]
            user_x[u] += item_genre_only[i]
            user_deg[u] += 1.0

        mask = user_deg > 0
        user_x[mask] = user_x[mask] / user_deg[mask].unsqueeze(1)

        activity_feat = torch.log1p(user_deg)
        activity_feat = activity_feat / activity_feat.max().clamp(min=1.0)
        user_x = torch.cat([user_x, activity_feat.unsqueeze(1)], dim=1)

        return user_x, item_x, category_x



movies_df_renamed = items_df.rename(columns={'category_ids': 'genre_ids'})
builder = TripartiteGraphBuilder(
    ratings_df=None,
    movies_df=movies_df_renamed,
    genre_map=genre_map,
    train_ratings=train_ratings
)

graph = builder.build().to(device)


# In[71]:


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


# Force user and item IDs to integers in all pair lists
val_pairs = [(int(u), int(i)) for u, i in val_pairs]
test_pairs = [(int(u), int(i)) for u, i in test_pairs]

# Also check your user_to_items_train keys
user_to_items_train = {int(k): v for k, v in user_to_items_train.items()}


# In[72]:


num_items = graph["item"].num_nodes

assert max(i for s in user_to_items_train.values() for i in s) < num_items
assert max(i for s in user_to_items_all.values() for i in s) < num_items

print("✅ user_to_items dicts are consistent with graph")


# In[73]:


num_items = graph['item'].num_nodes

# 1️⃣ No out-of-range items in training dict
assert max(i for s in user_to_items_train.values() for i in s) < num_items

# 2️⃣ No out-of-range items in ALL dict
assert max(i for s in user_to_items_all.values() for i in s) < num_items

# 3️⃣ val/test items are subset of train items
assert set(val_ratings.item_id).issubset(set(train_ratings.item_id))
assert set(test_ratings.item_id).issubset(set(train_ratings.item_id))

print("✅ user_to_items dicts aligned with model")


class LightGCNEncoder(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, num_layers, edge_index_ui):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers

        self.embedding = nn.Embedding(num_users + num_items, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        self.convs = nn.ModuleList([LGConv() for _ in range(num_layers)])

        # Build symmetric UI edge index (users 0..U-1, items U..U+I-1)
        u, i = edge_index_ui
        i_shifted = i + num_users

        ui = torch.stack([u,         i_shifted], dim=0)
        iu = torch.stack([i_shifted, u        ], dim=0)
        edge_index = torch.cat([ui, iu], dim=1)

        self.register_buffer("edge_index", edge_index)

    # --------------------------
    # DropEdge helper
    # Always samples from the ORIGINAL edge_index, not the
    # already-dropped one, so drop rate is consistent per layer.
    # --------------------------
    def _drop_edges(self, p: float):
        E    = self.edge_index.size(1)
        mask = torch.rand(E, device=self.edge_index.device) > p
        return self.edge_index[:, mask]

    # --------------------------
    # Forward
    # --------------------------
    def forward(self, drop_rate: float = 0.0):
        x   = self.embedding.weight          # (U+I, d)  — layer 0 embeddings
        out = x                              # accumulator starts at layer 0

        for conv in self.convs:
            # Each layer drops independently from the ORIGINAL graph
            ei = self._drop_edges(drop_rate) if drop_rate > 0.0 else self.edge_index
            x  = conv(x, ei)
            out = out + x                    # sum layers 0 .. L

        # Mean pooling over all layers (required by LightGCN paper)
        out = out / (self.num_layers + 1)

        return {
            "user": out[:self.num_users],
            "item": out[self.num_users:],
        }


# In[77]:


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
                aggr='mean'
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


# In[78]:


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

        # FIXED: Bias init for positive scores
        self.attn_mlp[-1].bias.data.fill_(2.0)  # Positive bias → higher logits, focused softmax

    def forward(self, path_embs):
        if not cfg.use_attention or len(path_embs) == 0:
            return torch.mean(path_embs, dim=0) if len(path_embs) > 0 else torch.zeros(cfg.hidden_dim, device=path_embs.device)

        # scores = self.attn_mlp(path_embs).squeeze(-1)
        # weights = F.softmax(scores, dim=0)

        # # In forward, after weights = F.softmax...
        # print(f"Debug: Attn weights mean={weights.mean():.3f}, top weight={weights.max():.3f} ( >0.2 for focus)")
        # agg_var = torch.var(torch.sum(weights.unsqueeze(-1) * path_embs, dim=0))
        # print(f"Debug: Agg var={agg_var:.3f} ( >0.05 for path signal)")
        # assert len(path_embs) > 0 or not cfg.use_paths, "Empty paths → fallback"
        # return torch.sum(weights.unsqueeze(-1) * path_embs, dim=0)

        # In PathAggregator.forward()
        scores = self.attn_mlp(path_embs).squeeze(-1)
        topk_vals, topk_idx = torch.topk(scores, k=min(3, len(scores)))
        weights = F.softmax(topk_vals, dim=0)
        return torch.sum(weights.unsqueeze(-1) * path_embs[topk_idx], dim=0)


# In[79]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np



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
            user_in_dim = train_graph["user"].x.size(-1)
            item_in_dim = train_graph["item"].x.size(-1)
            cat_in_dim  = train_graph["category"].x.size(-1)

            self.user_feat_proj = nn.Linear(user_in_dim, cfg.hidden_dim)
            self.item_feat_proj = nn.Linear(item_in_dim, cfg.hidden_dim)
            self.cat_feat_proj  = nn.Linear(cat_in_dim,  cfg.hidden_dim)

            self.user_id_emb = nn.Embedding(num_users, cfg.hidden_dim)
            self.item_id_emb = nn.Embedding(num_items, cfg.hidden_dim)
            self.cat_id_emb  = nn.Embedding(num_categories, cfg.hidden_dim)

            self.encoder = HeteroSAGEEncoder(
                input_dim=cfg.hidden_dim,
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
        if self.cfg.use_lightgcn:
            nn.init.xavier_uniform_(self.user_emb.weight)
            nn.init.xavier_uniform_(self.item_emb.weight)
            nn.init.xavier_uniform_(self.cat_emb.weight)
        else:
            nn.init.xavier_uniform_(self.user_feat_proj.weight)
            nn.init.zeros_(self.user_feat_proj.bias)

            nn.init.xavier_uniform_(self.item_feat_proj.weight)
            nn.init.zeros_(self.item_feat_proj.bias)

            nn.init.xavier_uniform_(self.cat_feat_proj.weight)
            nn.init.zeros_(self.cat_feat_proj.bias)

            nn.init.xavier_uniform_(self.user_id_emb.weight)
            nn.init.xavier_uniform_(self.item_id_emb.weight)
            nn.init.xavier_uniform_(self.cat_id_emb.weight)

    @property
    def path_weight(self):
        """Positive semantic path weight"""
        return F.softplus(self.path_weight_raw)

    # =========================
    # Embeddings
    # =========================
    # def get_embeddings(self):
    #     if self.cfg.use_lightgcn:
    #         out = self.encoder()
    #         return {
    #             "user": out["user"],
    #             "item": out["item"],
    #             "category": self.cat_emb.weight,
    #         }

    #     x_init = {
    #         "user": self.user_emb.weight,
    #         "item": self.item_emb.weight,
    #         "category": self.cat_emb.weight,
    #     }
    #     return self.encoder(x_init, self.train_graph.edge_index_dict)
    
    def get_embeddings(self):
        if self.cfg.use_lightgcn:
            out = self.encoder()
            return {
                "user": out["user"],
                "item": out["item"],
                "category": self.cat_emb.weight,
            }

        x_init = {
            "user": self.user_feat_proj(self.train_graph["user"].x) + self.user_id_emb.weight,
            "item": self.item_feat_proj(self.train_graph["item"].x) + self.item_id_emb.weight,
            "category": self.cat_feat_proj(self.train_graph["category"].x) + self.cat_id_emb.weight,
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
    def score_pair(self, u, i, x_dict):
        z_u = F.normalize(x_dict["user"][u], dim=-1)
        z_i = F.normalize(x_dict["item"][i], dim=-1)

        score = torch.dot(z_u, z_i)

        if self.cfg.use_paths:
            p_u = self.compute_user_path_profile(u, x_dict)
            if p_u is not None:
                score = score + self.path_weight * torch.dot(p_u, z_i)

        if getattr(self.cfg, "use_intent", False):
            z_int = self.compute_user_intent(u, x_dict)
            if z_int is not None:
                score = score + self.cfg.intent_weight * torch.dot(z_int, z_i)

        # ❌ IMPORTANT: no popularity/bias penalty here anymore
        return score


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
        Batch-safe wrapper around compute_user_path_profile.
        Returns:
            p_u_batch : (B, D) tensor
            mask      : (B,) bool tensor indicating valid paths
        """
        device = x_dict["item"].device
        D = x_dict["item"].size(1)

        p_u_list = []
        mask = []

        for u in users.tolist():
            p_u = self.compute_user_path_profile(u, x_dict, cache)
            if p_u is None:
                p_u_list.append(torch.zeros(D, device=device))
                mask.append(False)
            else:
                p_u_list.append(p_u)
                mask.append(True)

        p_u_batch = torch.stack(p_u_list, dim=0)        # (B, D)
        p_u_batch = p_u_batch.detach()
        mask = torch.tensor(mask, device=device)        # (B,)

        return p_u_batch, mask


# In[80]:


train_graph = graph

# In[81]:


# Replace only Cell 8 with the code above
model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

model


# In[82]:


# In[83]:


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

        pos_items = []
        neg_items = []

        for u in users:
            u_items = user_to_items_train.get(u)
            if not u_items:
                continue

            pos_items.append(random.choice(list(u_items)))
            rated = user_to_items_all[u]

            # ----------------------------
            # Oversample negatives (vectorized)
            # ----------------------------
            n_draw = num_neg * oversample_factor

            n_head = int(n_draw * mix)
            n_tail = n_draw - n_head

            neg_head = torch.multinomial(p_head, n_head, replacement=True)
            neg_tail = torch.multinomial(p_tail, n_tail, replacement=True)

            neg_pool = torch.cat([neg_head, neg_tail]).tolist()

            # ----------------------------
            # Filter rated items
            # ----------------------------
            negs = [i for i in neg_pool if i not in rated]

            # ----------------------------
            # Fallback (guaranteed)
            # ----------------------------
            while len(negs) < num_neg:
                cand = random.randint(0, num_items - 1)
                if cand not in rated:
                    negs.append(cand)

            neg_items.append(negs[:num_neg])

        yield (
            torch.tensor(users, device=device),
            torch.tensor(pos_items, device=device),
            torch.tensor(neg_items, device=device),
        )


# In[84]:


def build_neg_sampling_dist(item_pop, alpha=0.5, eps=1.0):
    """
    item_pop: 1D tensor [num_items] (train popularity)
    returns: probability distribution over items
    """
    pop = item_pop.float()
    inv_pop = 1.0 / (pop + eps).pow(alpha)
    probs = inv_pop / inv_pop.sum()
    return probs


# In[85]:


def build_pop_sampling_dist(item_pop, alpha=0.7, eps=1.0):
    # head-biased (hard negatives)
    w = (item_pop.float() + eps).pow(alpha)
    return (w / w.sum())

def build_invpop_sampling_dist(item_pop, alpha=0.2, eps=1.0):
    # tail-biased exploration
    w = 1.0 / (item_pop.float() + eps).pow(alpha)
    return (w / w.sum())


# In[87]:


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


# In[88]:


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


# In[89]:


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


# In[92]:


@torch.no_grad()
def item_exposure_vector(
    model,
    pairs,
    user_to_items_train,
    k=10,
):
    model.eval()
    x_dict = model.get_embeddings()
    num_items = x_dict["item"].size(0)

    exposure = torch.zeros(num_items, device=x_dict["item"].device)

    for (u, _) in pairs:
        rated = set(user_to_items_train.get(u, []))
        scores = model.score_all_items_fast(u, x_dict, rated)
        _, topk = torch.topk(scores, k)
        exposure[topk] += 1.0

    exposure /= exposure.sum().clamp(min=1.0)
    return exposure


# In[93]:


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


# In[94]:


def exposure_gini(exposure):
    x = exposure.cpu().numpy()
    x = np.sort(x)
    n = len(x)
    cumx = np.cumsum(x)
    return float(1 - 2 * np.sum(cumx) / (n * cumx[-1]) + 1 / n)


def exposure_entropy(exposure):
    x = exposure.clamp(min=1e-12)
    return float(-(x * torch.log(x)).sum().item())


# In[95]:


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


# In[96]:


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


# In[97]:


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


# In[98]:


def greedy_fair_rerank(scores, item_pop, k=10, alpha=0.2):
    """
    alpha ↑ = more fairness
    """
    pop_norm = item_pop / item_pop.max().clamp(min=1)
    fair_scores = scores - alpha * pop_norm
    _, topk = torch.topk(fair_scores, k)
    return topk


# In[99]:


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


# In[100]:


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


# In[101]:


# In[102]:


def damped_dual_update(lam, grad, eta, lam_max, beta):
    new_lam = lam + eta * grad
    lam = beta * lam + (1.0 - beta) * new_lam
    return float(np.clip(lam, 0.0, lam_max))


# In[103]:


user_to_items_train_set = {}
user_to_items_train_list = {}

for u, items in user_to_items_train.items():
    user_to_items_train_set[u] = set(items)
    user_to_items_train_list[u] = list(items)


# In[104]:


num_items = model.get_embeddings()["item"].size(0)
bad = []
for u, lst in user_to_items_train_list.items():
    if len(lst) > 0 and max(lst) >= num_items:
        bad.append((u, max(lst), num_items))
print("bad users:", bad[:5])
assert len(bad) == 0


# In[105]:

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
    try:
        model.get_embeddings = torch.compile(
            model.get_embeddings, mode="reduce-overhead", dynamic=False
        )
    except Exception as e:
        print(f"torch.compile skipped: {e}")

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
            num_neg=32,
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
                if cfg.use_bias_penalty and epoch % fairness_every == 0:

                    z_u_norm = F.normalize(z_u, dim=-1)                  # (B, d)

                    # Fix 3: randint (with replacement) instead of randperm.
                    # A few duplicates among 5k items don't change the proxy.
                    sample_idx = torch.randint(
                        0, num_items, (5_000,), device=device
                    )
                    z_items_sample = F.normalize(x_dict["item"][sample_idx], dim=-1)
                    scores_sampled = z_u_norm @ z_items_sample.t()       # (B, 5k)

                    topk_vals, topk_idx_s = torch.topk(
                        scores_sampled, min(K, scores_sampled.size(1)), dim=1
                    )
                    cutoff = topk_vals[:, -1]                            # (B,)

                    # ---- Tail margin constraint ----
                    sample_tail_mask = tail_mask_bool[sample_idx]        # bool, no recast
                    n_tail_in_sample = sample_tail_mask.sum().item()

                    if n_tail_in_sample > 0:
                        tail_scores_s = scores_sampled[:, sample_tail_mask]

                        m = min(num_tail_cand, tail_scores_s.size(1))
                        if tail_scores_s.size(1) >= m:
                            topm = torch.topk(tail_scores_s, m, dim=1).values
                            # tau_tail comes from the function arg now (no shadowing)
                            s_tail = tau_tail * torch.logsumexp(topm / tau_tail, dim=1)
                        else:
                            s_tail = tail_scores_s.max(dim=1).values

                        tail_violation = F.relu(cutoff + margin - s_tail)
                        loss = loss + cfg.lam_tail * proxy_scale_tail * tail_violation.mean()

                    # ---- Head exposure constraint ----
                    if cfg.lam_head > 0:
                        sample_head_mask = head_mask[sample_idx]         # float, used in mean
                        head_frac_s = sample_head_mask[topk_idx_s].mean(dim=1)
                        loss = loss + (
                            cfg.lam_head
                            * proxy_scale_head
                            * F.relu(head_frac_s - head_target_local).mean()
                        )

                    # ---- Entropy / platform diversity constraint ----
                    if cfg.lam_plat > 0:
                        p_sampled     = torch.softmax(scores_sampled / tau_proxy_local, dim=1)
                        entropy_proxy = -(
                            p_sampled * torch.log(p_sampled.clamp(min=1e-12))
                        ).sum(dim=1).mean()
                        entropy_shortfall = F.relu(entropy_target_local - entropy_proxy)
                        loss = loss + cfg.lam_plat * proxy_scale_plat * entropy_shortfall

                    # ---- Global exposure entropy ----
                    if use_global_exposure and epoch > game_warmup_epochs:
                        p_expo = torch.softmax(scores_sampled / tau_proxy_local, dim=1).mean(dim=0)
                        p_expo = p_expo / p_expo.sum().clamp(min=1e-12)
                        expo_entropy = -(p_expo * torch.log(p_expo.clamp(min=1e-12))).sum()
                        loss = loss - global_expo_coeff * expo_entropy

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

        # ==================================================
        # VALIDATION + DUAL UPDATE
        # ==================================================
        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():

                # ---- Standard ranking metrics ----
                val_res  = evaluate_model(val_pairs, user_to_items_train, k=K, mode="candidate")
                val_ndcg = val_res["NDCG@K"]

                # ---- Exposure shares ----
                exposure    = item_exposure_vector(model, val_pairs, user_to_items_train, k=K)
                total_expo  = exposure.sum().clamp(min=1e-8)
                head_share  = (exposure * head_mask).sum() / total_expo
                tail_share  = (exposure * tail_mask).sum() / total_expo
                entropy_expo = exposure_entropy(exposure)

                # ---- Proxy entropy (batched) ----
                x_dict_val     = model.get_embeddings()
                z_items_norm   = F.normalize(x_dict_val["item"], dim=-1)
                val_batch_size = 512

                entropy_proxy_list = []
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

                entropy_proxy_val = torch.cat(entropy_proxy_list).mean()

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
            if val_ndcg > best_ndcg + min_delta:
                best_ndcg  = val_ndcg
                bad_epochs = 0
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)
                print(f"  Saved best model (NDCG={best_ndcg:.4f})")
            else:
                bad_epochs += 1
                print(f"  No improvement ({bad_epochs}/{patience})")

            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

    print(f"\nTraining finished | Best NDCG@{K} = {best_ndcg:.4f}")
    return best_ndcg


# In[106]:


def recommend_topk(user, k, x_dict=None):
    model.eval()
    with torch.no_grad():
        if x_dict is None:
            x_dict = model.get_embeddings()

        rated = set(user_to_items_train.get(user, []))
        scores = model.score_all_items_fast(user, x_dict, rated)

        vals, idx = torch.topk(scores, k)
        return idx.tolist(), vals.tolist()


# In[107]:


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


# In[108]:


@torch.no_grad()
def recommend_topk_rerank(user, k, tail_items, alpha=0.15, beta=0.25, x_dict=None):
    model.eval()
    if x_dict is None:
        x_dict = model.get_embeddings()

    rated = set(user_to_items_train.get(user, []))
    scores = model.score_all_items_fast(user, x_dict, rated)

    topk = tail_pop_rerank(scores, model.item_pop, tail_items, k=k, alpha=alpha, beta=beta)
    return topk.tolist()


@torch.no_grad()
def evaluate_model(
    pairs,
    user_to_items_train,
    k=10,
    mode="full",
    num_neg=1024,
    neg_cache=None,
    batch_size=512,
):
    model.eval()
    x_dict = model.get_embeddings()
    num_items = x_dict["item"].size(0)

    all_prec, all_rec, all_ndcg = [], [], []
    coverage_items = set()

    user_to_gts = defaultdict(list)
    for u, i in pairs:
        user_to_gts[int(u)].append(int(i))
    unique_users = list(user_to_gts.keys())

    # ============================================================
    # MODE 1: FULL RANKING (unchanged)
    # ============================================================
    if mode == "full":
        z_items_all = F.normalize(x_dict["item"], dim=-1)

        for i in range(0, len(unique_users), batch_size):
            u_batch  = unique_users[i: i + batch_size]
            u_tensor = torch.tensor(u_batch, device=device)

            z_u    = F.normalize(x_dict["user"][u_tensor], dim=-1)
            scores = torch.matmul(z_u, z_items_all.t())

            if cfg.use_paths:
                p_cache_local = {}
                p_u_batch, _ = model.compute_user_path_profile_batch(u_tensor, x_dict, p_cache_local)
                scores += model.path_weight * torch.matmul(p_u_batch, z_items_all.t())

            for idx, user_id in enumerate(u_batch):
                rated = user_to_items_train.get(user_id)
                if rated:
                    scores[idx, list(rated)] = -1e9

            _, topk_indices = torch.topk(scores, k, dim=1)
            topk_np = topk_indices.cpu().numpy()
            coverage_items.update(topk_np.flatten().tolist())

            for idx, user_id in enumerate(u_batch):
                recs = topk_np[idx]
                gts  = user_to_gts[user_id]
                for gt in gts:
                    pos_array = np.where(recs == gt)[0]
                    if len(pos_array) > 0:
                        rank = pos_array[0]
                        all_rec.append(1.0)
                        all_prec.append(1.0 / k)
                        all_ndcg.append(1.0 / np.log2(rank + 2))
                    else:
                        all_rec.append(0.0)
                        all_prec.append(0.0)
                        all_ndcg.append(0.0)

    # ============================================================
    # MODE 2: CANDIDATE EVALUATION (vectorized)
    # ============================================================
    else:
        z_items_all = F.normalize(x_dict["item"], dim=-1)  # (N, d)
        NEG_INF = -1e9

        for i in range(0, len(unique_users), batch_size):
            u_batch = unique_users[i: i + batch_size]
            B = len(u_batch)

            u_tensor = torch.tensor(u_batch, device=device, dtype=torch.long)
            z_u = F.normalize(x_dict["user"][u_tensor], dim=-1)        # (B, d)

            # ---- Full score matrix for this user batch ----
            scores = z_u @ z_items_all.t()                              # (B, N)

            # ---- Flatten rated and GT (row, col) for this batch ----
            rated_rows, rated_cols = [], []
            gt_rows,    gt_cols    = [], []
            user_gt_lists = []
            max_gts = 0
            for idx, user_id in enumerate(u_batch):
                rated = user_to_items_train.get(user_id)
                if rated:
                    rlist = rated if isinstance(rated, list) else list(rated)
                    rated_rows.extend([idx] * len(rlist))
                    rated_cols.extend(rlist)

                gts_u = user_to_gts[user_id]
                user_gt_lists.append(gts_u)
                if gts_u:
                    gt_rows.extend([idx] * len(gts_u))
                    gt_cols.extend(gts_u)
                    if len(gts_u) > max_gts:
                        max_gts = len(gts_u)

            rated_rows_t = (
                torch.tensor(rated_rows, device=device, dtype=torch.long)
                if rated_rows else None
            )
            rated_cols_t = (
                torch.tensor(rated_cols, device=device, dtype=torch.long)
                if rated_cols else None
            )
            gt_rows_t = (
                torch.tensor(gt_rows, device=device, dtype=torch.long)
                if gt_rows else None
            )
            gt_cols_t = (
                torch.tensor(gt_cols, device=device, dtype=torch.long)
                if gt_cols else None
            )

            # ---- Mask rated items so they can't be in the candidate pool ----
            if rated_rows_t is not None:
                scores[rated_rows_t, rated_cols_t] = NEG_INF

            # ---- Sample num_neg negatives per user via random tiebreaker ----
            # rand_pool[b, j] = random in [0,1); we set rated/GT to -1 to exclude
            # them, then take top num_neg per row -> uniform sample without
            # replacement across the eligible set.
            rand_pool = torch.rand(B, num_items, device=device)
            if rated_rows_t is not None:
                rand_pool[rated_rows_t, rated_cols_t] = -1.0
            if gt_rows_t is not None:
                rand_pool[gt_rows_t, gt_cols_t] = -1.0

            num_neg_eff = min(num_neg, num_items - 1)
            _, neg_idx = torch.topk(rand_pool, num_neg_eff, dim=1)      # (B, num_neg)
            del rand_pool

            # ---- Pad GT lists into a fixed-shape tensor ----
            gt_padded = torch.zeros(B, max(max_gts, 1), device=device, dtype=torch.long)
            gt_valid  = torch.zeros(B, max(max_gts, 1), device=device, dtype=torch.bool)
            for idx, gts_u in enumerate(user_gt_lists):
                if gts_u:
                    g = torch.tensor(gts_u, device=device, dtype=torch.long)
                    gt_padded[idx, :g.size(0)] = g
                    gt_valid[idx, :g.size(0)]  = True

            # ---- Candidates = negatives + GTs ----
            cand_idx = torch.cat([neg_idx, gt_padded], dim=1)           # (B, num_neg + max_gts)

            # Gather candidate scores from the full score matrix
            cand_scores = torch.gather(scores, 1, cand_idx)
            # Invalidate padded GT slots
            pad_mask = torch.cat(
                [torch.zeros(B, num_neg_eff, dtype=torch.bool, device=device),
                 ~gt_valid],
                dim=1,
            )
            cand_scores = cand_scores.masked_fill(pad_mask, NEG_INF)

            # ---- Top-k within the candidate pool ----
            k_eff = min(k, cand_scores.size(1))
            _, topk_pos = torch.topk(cand_scores, k_eff, dim=1)         # (B, k)
            topk_items = torch.gather(cand_idx, 1, topk_pos)             # (B, k) item ids

            # ---- Coverage ----
            coverage_items.update(topk_items.flatten().cpu().tolist())

            # ---- Rank of each GT in topk (vectorised) ----
            # matches[b, t, g] = (topk_items[b, t] == gt_padded[b, g])
            matches = (topk_items.unsqueeze(2) == gt_padded.unsqueeze(1))  # (B, k, max_gts)
            matches = matches & gt_valid.unsqueeze(1)                      # only valid GTs

            any_match = matches.any(dim=1)                                  # (B, max_gts)
            # argmax on bool gives first True; valid only when any_match=True
            ranks = matches.float().argmax(dim=1)                           # (B, max_gts)

            ndcg = torch.where(
                any_match,
                1.0 / torch.log2(ranks.float() + 2.0),
                torch.zeros_like(ranks, dtype=torch.float),
            )
            rec  = any_match.float()
            prec = rec / k

            # Collect only over valid GT slots
            all_ndcg.extend(ndcg.masked_select(gt_valid).cpu().tolist())
            all_rec.extend (rec.masked_select(gt_valid).cpu().tolist())
            all_prec.extend(prec.masked_select(gt_valid).cpu().tolist())

    print(
        f"[Eval Done] NDCG@{k}={np.mean(all_ndcg):.4f} | "
        f"Recall@{k}={np.mean(all_rec):.4f} | "
        f"Prec@{k}={np.mean(all_prec):.4f} | "
        f"Coverage={len(coverage_items)/num_items:.4f}",
        flush=True,
    )

    return {
        "Precision@K": float(np.mean(all_prec)),
        "Recall@K":    float(np.mean(all_rec)),
        "NDCG@K":      float(np.mean(all_ndcg)),
        "Coverage":    float(len(coverage_items) / num_items),
    }



graph.edge_index_dict.keys()


# In[111]:


# Train
# train_model()


# In[112]:


# import torch

# # Load the state dict
# checkpoint = torch.load('models/model_static_seed42.pth', map_location=device)  # map_location for CPU/GPU switch

# # Load into model
# model.load_state_dict(checkpoint)
# print("Model loaded successfully!")


# In[113]:


# with torch.no_grad():
#     w = model.encoder.embedding.weight
#     print("Emb norm mean:", w.norm(dim=1).mean().item(), "std:", w.std().item())


# In[114]:


# evaluate_model(test_pairs, user_to_items_train, k=10, mode="full")


# In[115]:


# evaluate_model(test_pairs, user_to_items_train, k=10, mode="candidate")


# In[ ]:





# In[116]:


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


# In[117]:


import copy

def set_experiment_mode(cfg_base, mode):
    """
    mode ∈ {"baseline", "static", "game"}
    Returns a NEW cfg object (safe).
    """
    cfg = copy.deepcopy(cfg_base)

    # ---------- COMMON ----------
    cfg.use_lightgcn = False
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


# In[118]:

def build_fixed_tail(model, tail_frac=0.20, min_inter=5):
    pop = model.item_pop.detach().cpu()  # ← use model's own pop, not recomputed
    
    eligible = pop >= min_inter
    thr = torch.quantile(pop[eligible].float(), tail_frac)
    tail_idx = torch.where((pop <= thr) & eligible)[0]
    return set(tail_idx.tolist())



# In[119]:


# len(TAIL_ITEMS)


# In[120]:


seeds = [42]#, 43, 44, 45, 46]#, 47, 48, 49, 50, 51]

def run_multi_seed_experiment(
    seeds=seeds,
    tag="baseline",
    K=10,
    MIN_INTERACTIONS=10,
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
            save_path=f"models/gs_model_{tag}_seed{seed}.pth",
            MIN_INTERACTIONS=MIN_INTERACTIONS,
            K=K
        )

        # 5️⃣ LOAD BEST
        model.load_state_dict(
            torch.load(
                f"models/gs_model_{tag}_seed{seed}.pth",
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

        # ---- Tail Exposure (DISTIRBUTIONAL not slot based) ----
        # test_res["TailExposure@10"] = tail_exposure_at_k(
        #     test_pairs,
        #     user_to_items_train,
        #     TAIL_ITEMS,
        #     k=K
        # )

        # ---- Global exposure metrics ----
        exposure = item_exposure_vector(
            model, test_pairs, user_to_items_train, k=K
        )

        # ---- Distributional Tail Exposure (CORRECT) ----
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


# In[121]:

def load_baseline_results(seeds=[42], tag="baseline", K=10):
    results = []
    for seed in seeds:
        print(f"Loading {tag} seed {seed}")

        cfg = Config()
        cfg = set_experiment_mode(cfg_base=cfg, mode=tag)

        reset_for_seed(seed)
        model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
        globals()["model"] = model

        model.load_state_dict(
            torch.load(f"models/gs_model_{tag}_seed{seed}.pth", map_location=device)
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

# baseline_results = load_baseline_results()


baseline_results = run_multi_seed_experiment(tag="baseline")

# In[126]:


# static_results   = run_multi_seed_experiment(tag="static")


# In[ ]:

def load_game_results(seeds=[42], tag="baseline", K=10):
    results = []
    for seed in seeds:
        print(f"Loading {tag} seed {seed}")

        cfg = Config()
        cfg = set_experiment_mode(cfg_base=cfg, mode=tag)

        reset_for_seed(seed)
        model = GraphGameRec(train_graph=train_graph, cfg=cfg).to(device)
        globals()["model"] = model

        model.load_state_dict(
            torch.load(f"models/gs_model_{tag}_seed{seed}.pth", map_location=device)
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

# game_results = load_game_results(seeds=[42], tag="game", K=10)


game_results = run_multi_seed_experiment(tag="game")


# In[ ]:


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

    print("\n=== CHANGE BASELINE → GAME ===  GRAPHSAGE")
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

summarize(baseline_results, "BASELINE")

summarize(game_results, "GAME")


# In[ ]:


higher_is_better = {
    "Precision@K", "Recall@K", "NDCG@K", "Coverage",
    "TailRecall@10", "TailExposure@10", "ExposureEntropy",
    "ILD@10"
}

compare_to_baseline(baseline_results, game_results,
                    higher_is_better=higher_is_better)
