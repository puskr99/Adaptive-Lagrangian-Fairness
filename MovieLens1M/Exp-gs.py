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
    dataset_name = "ml-1m"

    # Model
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 2       
    dropout = 0.0

    # Training
    batch_size = 1024    # keep same
    lr = 1e-3            # ← was 2e-3 for SAGE, lower for LightGCN
    epochs = 1000
    early_stop_patience = 20   # ← was 15, LightGCN converges slower
    weight_decay = 1e-4
    l2_reg = 1e-4        # ← LightGCN needs this, SAGE doesn't

    # Fairness
    head_frac = 0.10
    tail_frac = 0.20

    head_target = 0.20
    tail_target = 0.15
    entropy_target = 7.5

    # Dual variables
    lam_head = 0.0
    lam_tail = 0.0
    lam_plat = 0.0
    eta_tail = 0.05      # ← higher than SAGE's 0.05, LightGCN is more stable
    eta_head = 0.03
    eta_plat = 0.02
    lam_max_tail = 5.0   # ← higher than SAGE's 4.0
    lam_max_head = 2.0
    lam_max_plat = 1.5

    margin_train = 0.08

    # Proxy
    tau_proxy = 0.1
    proxy_scale_head = 2.5
    proxy_scale_tail = 4.0   # ← higher than SAGE's 4.0
    proxy_scale_plat = 0.5

    # Backbone
    use_lightgcn = False  # ← key difference
    use_bert = False
    use_attention = False
    use_intent = False

    # Dual control
    game_warmup_epochs = 50   # ← less warmup needed than SAGE
    dual_damping = 0.70

    num_tail_cand = 15

    use_paths = False
    path_weight_init = 0.01
    path_coeff = 0.05   # how much it affects (-) the loss
    path_margin = 0.05

    head_tail_mix_ratio = 0.8
    torch_random_seed = 42
    use_global_exposure = False
    global_expo_coeff = 0.07

cfg = Config()
torch.manual_seed(cfg.torch_random_seed)


# In[62]:


def load_movielens_1m():
    # 1. Ratings: ratings.dat → user_id, item_id, rating, timestamp
    ratings = pd.read_csv(
        'ml-1m/ratings.dat',
        sep='::',
        names=['user_id', 'item_id', 'rating', 'timestamp'],
        encoding='latin-1',
    )
    ratings['user_id'] -= 1
    ratings['item_id'] -= 1

    # 2. Movies: movies.dat → item_id, title, genres (pipe-separated)
    movies = pd.read_csv(
        'ml-1m/movies.dat',
        sep='::',
        engine='python',
        names=['item_id', 'title', 'genres'],
        encoding='latin-1',

    )
    movies['item_id'] -= 1

    # 3. Build genre vocabulary
    all_genres = sorted(
        {g for row in movies['genres'] for g in row.split('|')}
    )
    genre_map = {i: g for i, g in enumerate(all_genres)}
    genre_to_id = {g: i for i, g in genre_map.items()}

    # 4. Convert genres → list of IDs
    movies['genre_ids'] = movies['genres'].apply(
        lambda x: [genre_to_id[g] for g in x.split('|')]
    )

    return ratings, movies, genre_map

ratings_df, movies_df, genre_map = load_movielens_1m()

print(f"Loaded:")
print(f"  Ratings: {len(ratings_df):,}")
print(f"  Users: {ratings_df['user_id'].nunique():,}")
print(f"  Items: {ratings_df['item_id'].nunique():,}")
print(f"  Genres: {len(genre_map)}")
print(f"  Sample rating: {ratings_df.iloc[0].to_dict()}")


# In[63]:


print(ratings_df.columns)
ratings_df.head()


# In[64]:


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



# In[70]:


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
        if isinstance(self.movies_df['genres'].iloc[0], str):
            self.movies_df['genres'] = self.movies_df['genres'].apply(
                lambda g: g.split('|') if isinstance(g, str) else []
            )

        # -------------------------------
        # Create node ID sets
        # -------------------------------
        self.user_ids = sorted(train_ratings['user_id'].unique())
        self.item_ids = sorted(train_ratings['item_id'].unique())

        # Build categories dynamically from actual movies_df
        all_genres = set()
        for g_list in self.movies_df['genres']:
            if isinstance(g_list, list):
                all_genres.update(g_list)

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
        data['user','rates','item'].edge_attr = torch.tensor(
            self.train_ratings['rating'].values,
            dtype=torch.float
        ).unsqueeze(1)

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

            genres = row.iloc[0]['genres']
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
            genres = row["genres"]
            if isinstance(genres, str):
                genres = genres.split("|")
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



builder = TripartiteGraphBuilder(
    ratings_df=None,
    movies_df=movies_df,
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

# In[76]:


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
            # Apply DropEdge every layer
            if drop_rate > 0:
                edge_index = self._drop_edges(edge_index, drop_rate)

            x = conv(x, edge_index)
            out = out + x

        # out = out / (self.num_layers + 1)

        user_emb = out[:self.num_users]
        item_emb = out[self.num_users:]
        return {"user": user_emb, "item": item_emb}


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

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm

def train_model(
    model,
    cfg,
    save_path="models/graph_game_rec_model.pth",
    eval_every=10,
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

    user_list = list(user_to_items_train.keys())
    best_ndcg = -float("inf")
    bad_epochs = 0

    print(f"\n🚀 Training {cfg.epochs} epochs | GT={cfg.use_game_theory} | Paths={cfg.use_paths}")

    # ======================================================
    # 1. PRECOMPUTE POPULATION SPLITS
    # ======================================================
    with torch.no_grad():
        pop = model.item_pop.detach()
        num_items = pop.numel()

        # Head items
        head_k = max(1, int(cfg.head_frac * num_items))
        head_top = torch.topk(pop, head_k).indices
        head_mask = torch.zeros(num_items, device=device)
        head_mask[head_top] = 1.0

        # Reachable tail items
        eligible = pop >= MIN_INTERACTIONS
        thr = torch.quantile(pop[eligible].float(), cfg.tail_frac)
        tail_idx = torch.where((pop <= thr) & eligible)[0]
        TAIL_ITEMS = set(tail_idx.tolist())
        tail_mask = torch.zeros(num_items, device=device)
        tail_mask[tail_idx] = 1.0

        # Sampling distributions
        p_head = build_pop_sampling_dist(model.item_pop, alpha=0.75)
        p_tail = build_invpop_sampling_dist(model.item_pop, alpha=0.25)

    game_warmup_epochs = cfg.game_warmup_epochs

    # ======================================================
    # 2. TRAINING LOOP
    # ======================================================
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_epoch_loss = 0.0
        batch_count = 0

        for batch_users, batch_pos, batch_neg in get_batch(
            user_list,
            batch_size=cfg.batch_size,
            num_neg=32,
            p_head=p_head,
            p_tail=p_tail,
            mix=cfg.head_tail_mix_ratio
        ):
            optimizer.zero_grad()
            x_dict = model.get_embeddings()

            z_u   = x_dict["user"][batch_users]
            z_pos = x_dict["item"][batch_pos]
            z_neg = x_dict["item"][batch_neg]

            # --- A. Base Recommendation Loss ---
            base_loss = multi_negative_softmax_loss(z_u, z_pos, z_neg, tau=0.1)
            # tail_pos_mask = torch.tensor(
            #     [1.0 if int(i) in TAIL_ITEMS else 0.0 for i in batch_pos.tolist()],
            #     device=device
            # )

            # sample_weights = 1.0 + 0.3 * tail_pos_mask   # try 2x weight for tail positives

            # base_loss = multi_negative_softmax_loss_weighted(
            #     z_u=z_u,
            #     z_pos=z_pos,
            #     z_neg=z_neg,
            #     sample_weights=sample_weights,
            #     tau=0.1
            # )
            current_batch_loss = base_loss 

            # --- B. Backbone Regularization ---
            if cfg.use_lightgcn:
                emb = model.encoder.embedding.weight
                reg = cfg.l2_reg * (emb[batch_users].pow(2).sum() + emb[batch_pos + model.encoder.num_users].pow(2).sum())
                current_batch_loss += reg

            # --- C. Fairness Differentiable Proxies ---
            if cfg.use_bias_penalty and epoch % fairness_every == 0:
                z_u_norm = F.normalize(z_u, dim=-1)
                z_items_norm = F.normalize(x_dict["item"], dim=-1)
                scores_all = z_u_norm @ z_items_norm.t()

                # Fast Masking for differentiable top-k
                mask = torch.zeros_like(scores_all, dtype=torch.bool)
                for bi in range(batch_users.size(0)):
                    u = int(batch_users[bi])
                    rated_list = user_to_items_train_list.get(u)
                    if rated_list: mask[bi, rated_list] = True
                scores_all = scores_all.masked_fill(mask, -1e9)

                topk_vals, topk_idx = torch.topk(scores_all, K, dim=1)
                cutoff = topk_vals[:, -1]

                # 1. Tail Constraint (Push best tail items above K-th rank)
                if tail_idx.numel() > 0:
                    tail_scores = scores_all[:, tail_idx]
                    num_cands = min(cfg.num_tail_cand, tail_scores.size(1))
                    topm_vals = torch.topk(tail_scores, num_cands, dim=1).values
                    s_tail_soft = tau_tail * torch.logsumexp(topm_vals / tau_tail, dim=1)
                    
                    tail_violation = F.relu(cutoff + margin - s_tail_soft)
                    f_tail_loss = cfg.lam_tail * cfg.proxy_scale_tail * tail_violation.mean()
                    
                    # Log-scale clamping to prevent fairness from drowning out gradient
                    current_batch_loss += f_tail_loss # torch.clamp(f_tail_loss, max=base_loss.item() * 0.4)

                # 2. Head Constraint (Limit head items in Top-K)
                head_frac_topk = head_mask[topk_idx].mean(dim=1)
                f_head_loss = cfg.lam_head * cfg.proxy_scale_head * F.relu(head_frac_topk - cfg.head_target).mean()
                current_batch_loss += f_head_loss

                # 3. Platform Diversity (Entropy)
                if cfg.lam_plat > 0:
                    p_all = torch.softmax(scores_all / cfg.tau_proxy, dim=1)
                    entropy_proxy = -(p_all * torch.log(p_all.clamp(min=1e-12))).sum(dim=1).mean()
                    f_plat_loss = cfg.lam_plat * cfg.proxy_scale_plat * F.relu(cfg.entropy_target - entropy_proxy)
                    current_batch_loss += f_plat_loss

            # --- D. Semantic Tripartite Paths (Accuracy Recovery) ---
            if cfg.use_paths and epoch > cfg.game_warmup_epochs:
                p_u_batch, mask_u = model.compute_user_path_profile_batch(batch_users, x_dict)
                if mask_u.any():
                    pos_sim = (p_u_batch[mask_u] * z_pos[mask_u]).sum(dim=-1)
                    neg_sim = (p_u_batch[mask_u] * z_neg[mask_u].mean(dim=1)).sum(dim=-1)
                    path_loss = F.relu(cfg.path_margin - (pos_sim - neg_sim)).mean()
                    current_batch_loss += cfg.path_coeff * model.path_weight * path_loss

            # Backprop
            current_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_epoch_loss += current_batch_loss.item()
            batch_count += 1

        # ======================================================
        # 3. VALIDATION & DUAL UPDATE (THE GAME)
        # ======================================================
        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                val_res = evaluate_model(val_pairs, user_to_items_train, k=K, mode="full")
                val_ndcg = val_res["NDCG@K"]

                exposure = item_exposure_vector(model, val_pairs, user_to_items_train, k=K)
                head_share = (exposure * head_mask).sum()
                tail_share = (exposure * tail_mask).sum()
                
                # Signal for Game Theory (Dual Variables)
                v_head = head_share.item() - cfg.head_target
                v_tail = cfg.tail_target - tail_share.item()
                
                print(f"Epoch {epoch:3d} | NDCG: {val_ndcg:.4f} | TailExpo: {tail_share:.3f} | HeadExpo: {head_share:.3f}")

            if cfg.use_game_theory and epoch > game_warmup_epochs:
                cfg.lam_tail = damped_dual_update(cfg.lam_tail, v_tail, cfg.eta_tail, cfg.lam_max_tail, cfg.dual_damping)
                cfg.lam_head = damped_dual_update(cfg.lam_head, v_head, cfg.eta_head, cfg.lam_max_head, cfg.dual_damping)
                print(f"  Duals updated -> λ_tail: {cfg.lam_tail:.3f}, λ_head: {cfg.lam_head:.3f}")

            # Early Stopping Check
            if val_ndcg > best_ndcg + min_delta:
                best_ndcg = val_ndcg
                bad_epochs = 0
                torch.save(model.state_dict(), save_path)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print("⛔ Early stopping triggered.")
                    break

    print(f"\n✅ Final Best NDCG@{K}: {best_ndcg:.4f}")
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


# In[109]:


@torch.no_grad()
def evaluate_model(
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


# def build_fixed_tail(user_to_items_train, num_items, tail_frac=0.20, min_inter=5):
#     pop = torch.zeros(num_items)

#     for items in user_to_items_train.values():
#         for i in items:
#             pop[i] += 1

#     eligible = pop >= min_inter
#     thr = torch.quantile(pop[eligible].float(), tail_frac)

#     tail_idx = torch.where((pop <= thr) & eligible)[0]
#     return set(tail_idx.tolist())

def build_fixed_tail(model, tail_frac=0.20, min_inter=5):
    pop = model.item_pop.detach().cpu()  # ← use model's own pop, not recomputed
    
    eligible = pop >= min_inter
    thr = torch.quantile(pop[eligible].float(), tail_frac)
    tail_idx = torch.where((pop <= thr) & eligible)[0]
    return set(tail_idx.tolist())

# TAIL_ITEMS = build_fixed_tail( user_to_items_train, num_items=train_graph["item"].num_nodes )

# TAIL_ITEMS = build_fixed_tail(model, tail_frac=cfg.tail_frac, min_inter=5)
# print(f"TAIL_ITEMS size: {len(TAIL_ITEMS)}")
# print(f"Tail GT in test: {sum(1 for (_, gt) in test_pairs if gt in TAIL_ITEMS)}")

# In[119]:

# len(TAIL_ITEMS)


# In[120]:


seeds = [42, 43, 44, 45, 46]#, 47, 48, 49, 50, 51]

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

        TAIL_ITEMS = build_fixed_tail(model, tail_frac=cfg.tail_frac, min_inter=5)
        print(f"TAIL_ITEMS size: {len(TAIL_ITEMS)}")
        print(f"Tail GT in test: {sum(1 for (_, gt) in test_pairs if gt in TAIL_ITEMS)}")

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


# baseline_results = run_multi_seed_experiment(tag="baseline")


# In[126]:


# static_results   = run_multi_seed_experiment(tag="static")


# In[ ]:


# game_results = run_multi_seed_experiment(tag="game")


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


# In[ ]:


higher_is_better = {
    "Precision@K", "Recall@K", "NDCG@K", "Coverage",
    "TailRecall@10", "TailExposure@10", "ExposureEntropy",
    "ILD@10"
}

if __name__ == "__main__":
    baseline_results = run_multi_seed_experiment(tag="baseline")
    game_results = run_multi_seed_experiment(tag="game")
    summarize(baseline_results, "BASELINE")
    summarize(game_results, "GAME")
    compare_to_baseline(baseline_results, game_results, higher_is_better=higher_is_better)