"""
Company name clustering using:
  1. TF-IDF character n-grams  → sparse vectors (handles typos/abbreviations)
  2. FAISS                     → fast nearest-neighbor search
  3. Connected components      → final cluster assignment

Ground-truth cluster_id is available for evaluation but NOT used during clustering.
"""

import sqlite3
import numpy as np
import pandas as pd
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import networkx as nx
from collections import defaultdict

DB_PATH = "companies.db"
SIMILARITY_THRESHOLD = 0.95   # cosine similarity cutoff — tune this
TOP_K = 20                    # neighbours to fetch per row from FAISS

# ── 1. Load data ──────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql("SELECT id, cluster_id, canonical_name, raw_name FROM company_names", conn)
print(f"Loaded {len(df):,} rows")

raw_names = df["raw_name"].tolist()

# ── 2. TF-IDF character n-gram vectors ───────────────────────────────────────
print("Vectorising with TF-IDF character n-grams …")
vectorizer = TfidfVectorizer(
    analyzer="char_wb",   # character n-grams with word boundary padding
    ngram_range=(2, 4),   # 2- to 4-character shingles
    min_df=1,
    sublinear_tf=True,
)
tfidf_matrix = vectorizer.fit_transform(raw_names)   # sparse (N x vocab)

# L2-normalise so dot product == cosine similarity
dense = normalize(tfidf_matrix, norm="l2").toarray().astype("float32")
N, D = dense.shape
print(f"  Vector shape: {N} x {D}")

# ── 3. FAISS index ────────────────────────────────────────────────────────────
print("Building FAISS index …")
index = faiss.IndexFlatIP(D)   # Inner Product on L2-normalised vecs = cosine sim
index.add(dense)

print(f"Searching top-{TOP_K} neighbours for each of {N:,} rows …")
similarities, indices = index.search(dense, TOP_K + 1)   # +1 because self is included

# ── 4. Build similarity graph & connected components ─────────────────────────
print("Building similarity graph …")
G = nx.Graph()
G.add_nodes_from(range(N))

for i in range(N):
    for rank in range(1, TOP_K + 1):          # skip rank 0 (self)
        j = int(indices[i, rank])
        sim = float(similarities[i, rank])
        if j == -1:
            break
        if sim >= SIMILARITY_THRESHOLD:
            G.add_edge(i, j, weight=sim)

print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

components = list(nx.connected_components(G))
print(f"  Connected components (predicted clusters): {len(components):,}")

# Assign predicted cluster label
pred_cluster = np.zeros(N, dtype=int)
for cluster_id, component in enumerate(components):
    for node in component:
        pred_cluster[node] = cluster_id

df["pred_cluster"] = pred_cluster

# ── 5. Evaluation against ground truth ───────────────────────────────────────
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ari  = adjusted_rand_score(df["cluster_id"], df["pred_cluster"])
nmi  = normalized_mutual_info_score(df["cluster_id"], df["pred_cluster"])

gt_clusters   = df["cluster_id"].nunique()
pred_clusters = df["pred_cluster"].nunique()

print("\n── Evaluation ───────────────────────────────────────────────")
print(f"  Ground-truth clusters  : {gt_clusters:,}")
print(f"  Predicted clusters     : {pred_clusters:,}")
print(f"  Adjusted Rand Index    : {ari:.4f}  (1.0 = perfect)")
print(f"  Normalised Mutual Info : {nmi:.4f}  (1.0 = perfect)")

# ── 6. Save results back to SQLite ───────────────────────────────────────────
print("\nSaving predictions to SQLite …")
cur = conn.cursor()
cur.execute("DROP TABLE IF EXISTS company_clusters")
cur.execute("""
    CREATE TABLE company_clusters (
        id              INTEGER PRIMARY KEY,
        raw_name        TEXT,
        canonical_name  TEXT,
        gt_cluster_id   INTEGER,
        pred_cluster_id INTEGER
    )
""")
rows = [
    (int(row.id), row.raw_name, row.canonical_name,
     int(row.cluster_id), int(row.pred_cluster))
    for row in df.itertuples()
]
cur.executemany(
    "INSERT INTO company_clusters VALUES (?, ?, ?, ?, ?)", rows
)
conn.commit()
conn.close()
print("Saved table: company_clusters")

# ── 7. Show sample clusters ───────────────────────────────────────────────────
print("\n── Sample predicted clusters ────────────────────────────────")
sample_df = df.groupby("pred_cluster").filter(lambda x: 1 < len(x) <= 8)
shown = 0
for cid, grp in sample_df.groupby("pred_cluster"):
    if shown >= 8:
        break
    names = grp["raw_name"].tolist()
    canonical = grp["canonical_name"].iloc[0]
    print(f"\n  Cluster {cid}  (canonical: {canonical})")
    for n in names:
        print(f"    · {n}")
    shown += 1
