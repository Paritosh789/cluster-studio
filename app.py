"""
Cluster Studio — multi-strategy company name clustering with LLM canonicalisation.
Upload Excel/CSV → (optional) LLM resolve → cluster → visualise → download.
"""

import io
import json
import os
import re
import time
from collections import Counter

import faiss
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rapidfuzz.distance import JaroWinkler
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cluster Studio",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""<style>
[data-testid="stMetric"] {
    background:#1e2130;border:1px solid #2d3250;
    border-radius:14px;padding:18px 22px;
}
[data-testid="stMetricValue"] {color:#818cf8;font-size:2rem}
[data-testid="stMetricLabel"] {color:#94a3b8;font-size:.82rem;letter-spacing:.04em}
div.stButton>button[kind="primary"] {
    background:linear-gradient(135deg,#667eea,#764ba2);
    border:none;border-radius:10px;font-weight:600;
    letter-spacing:.03em;padding:.55rem 1.4rem;width:100%;
}
div.stButton>button[kind="primary"]:hover{opacity:.88}
[data-testid="stSidebar"]{background:#141722}
[data-testid="stSidebar"] hr{border-color:#2d3250}
.stTabs [data-baseweb="tab"]{font-weight:500;font-size:.95rem}
div.stDownloadButton>button{width:100%;border-radius:10px;font-weight:600;margin-bottom:6px}
.step-card {
    background:#1e2130;border:1px solid #2d3250;border-radius:10px;
    padding:14px 18px;margin-bottom:10px;
}
.pill {display:inline-block;border-radius:6px;padding:2px 10px;font-size:.78rem;font-weight:600;margin-right:4px}
.pill-blue  {background:#2d3a6e;color:#818cf8}
.pill-green {background:#1a3d2e;color:#34d399}
.pill-amber {background:#3d2e1a;color:#f59e0b}
.pill-pink  {background:#3d1a2e;color:#f472b6}
.pill-cyan  {background:#1a2e3d;color:#22d3ee}
</style>""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
for _k in ("results_df", "dense", "coords_2d", "coords_idx",
           "name_col", "report", "llm_map", "cluster_on"):
    if _k not in st.session_state:
        st.session_state[_k] = None


# ── General helpers ────────────────────────────────────────────────────────────

def conf_label(s):
    return "High" if s >= 0.80 else ("Medium" if s >= 0.55 else "Low")

def to_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="Results")
    return buf.getvalue()

def compute_2d(dense: np.ndarray, method: str, max_pts: int):
    N = len(dense)
    rng = np.random.RandomState(42)
    idx = rng.choice(N, min(N, max_pts), replace=False) if N > max_pts else np.arange(N)
    sample = dense[idx]
    n_svd = min(50, sample.shape[1] - 1, sample.shape[0] - 1)
    reduced = TruncatedSVD(n_components=n_svd, random_state=42).fit_transform(sample)
    if method == "t-SNE":
        coords = TSNE(n_components=2, random_state=42,
                      perplexity=min(30, len(reduced) - 1),
                      n_iter=500).fit_transform(reduced)
    else:
        coords = reduced[:, :2]
    return coords, idx


# ── LLM canonicalisation ───────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    """Robustly pull the first JSON object out of an LLM response."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return {}


CANON_PROMPT = """\
You are an expert on Indian companies — listed (NSE/BSE) and well-known unlisted businesses.

I will give you a numbered list of RAW company name strings entered by sales reps.
They may contain: typos, abbreviations, OCR errors (1→l, 0→O), missing spaces,
random caps, filler words (pvt, ltd, & co), partial names, phonetic spellings.

For each number, return the most likely REAL canonical Indian company name.
Use your knowledge of actual Indian companies. If a name is already correct, return it unchanged.
If you genuinely cannot identify the company, return your best guess — never return an empty string.

IMPORTANT — respond with ONLY a valid JSON object, nothing else:
{{"1": "Canonical Name", "2": "Canonical Name", ...}}

Names:
{numbered}
"""

def llm_canonicalize(unique_names: list, api_key: str, model: str,
                     batch_size: int = 50) -> dict:
    """
    Sends unique raw names to Claude in batches.
    Returns dict: raw_name → canonical_name.
    """
    client = anthropic.Anthropic(api_key=api_key)
    result_map = {}

    batches = [unique_names[i:i + batch_size]
               for i in range(0, len(unique_names), batch_size)]

    prog = st.progress(0.0)
    status = st.empty()

    for b_idx, batch in enumerate(batches):
        status.markdown(
            f"🤖 Asking Claude · batch **{b_idx + 1} / {len(batches)}** "
            f"({len(batch)} names)…"
        )
        numbered = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(batch))

        for attempt in range(3):
            try:
                resp = client.messages.create(
                    model=model,
                    max_tokens=1500,
                    messages=[{
                        "role": "user",
                        "content": CANON_PROMPT.format(numbered=numbered),
                    }],
                )
                parsed = _extract_json(resp.content[0].text)
                for i, raw in enumerate(batch):
                    canon = parsed.get(str(i + 1), "").strip()
                    result_map[raw] = canon if canon else raw
                break
            except Exception:
                if attempt == 2:
                    for raw in batch:
                        result_map[raw] = raw   # fallback: keep original
                else:
                    time.sleep(2 ** attempt)

        prog.progress((b_idx + 1) / len(batches))

    prog.empty()
    status.empty()
    return result_map


# ── Clustering pipeline ────────────────────────────────────────────────────────

def run_pipeline(names: list, strategy: str, threshold: float, top_k: int):
    """
    Called inside a st.status() block — st.write/markdown goes into the live log.
    Returns (pred, conf, dense, report).
    """
    N = len(names)
    report = {"strategy": strategy, "threshold": threshold, "n_names": N}

    # Step 1 — TF-IDF ──────────────────────────────────────────────────────────
    st.markdown("### Step 1 — TF-IDF Character N-gram Vectorisation")
    st.caption(
        "Converts each name to a **character 2–4-gram TF-IDF vector**.  \n"
        "Working at character level handles typos, abbreviations, OCR noise.  \n"
        "L2-normalised so dot product = cosine similarity."
    )
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                          min_df=1, sublinear_tf=True)
    dense = normalize(vec.fit_transform(names), norm="l2").toarray().astype("float32")
    D = dense.shape[1]
    report["n_features"] = D
    st.success(f"✓  {N:,} names  →  **{D:,}** n-gram features")

    # Step 2 — FAISS ───────────────────────────────────────────────────────────
    st.markdown(f"### Step 2 — FAISS Nearest-Neighbour Search  (top {top_k})")
    st.caption(
        "Builds a flat inner-product index; fetches the top-k most similar "
        "candidates per name — far faster than brute-force O(N²).  \n"
        "All subsequent metrics are scored against these candidates only."
    )
    index = faiss.IndexFlatIP(D)
    index.add(dense)
    sims, nbrs = index.search(dense, top_k + 1)

    candidates, tfidf_map = [], {}
    for i in range(N):
        for r in range(1, top_k + 1):
            j = int(nbrs[i, r])
            s = float(sims[i, r])
            if j == -1 or j <= i:
                continue
            candidates.append((i, j))
            tfidf_map[(i, j)] = s

    tfidf_above = sum(1 for s in tfidf_map.values() if s >= threshold)
    report.update({"n_candidates": len(candidates), "tfidf_above": tfidf_above})
    st.success(
        f"✓  **{len(candidates):,}** candidate pairs  |  "
        f"**{tfidf_above:,}** pairs above threshold ({threshold:.2f}) by TF-IDF"
    )

    # Step 3a — Jaro-Winkler ───────────────────────────────────────────────────
    jaro_map = {}
    report.update({"jaro_above": 0, "jw_unique_examples": []})

    if strategy in ("Jaro-Winkler", "Ensemble — OR of all three"):
        st.markdown("### Step 3a — Jaro-Winkler Scoring")
        st.caption(
            "Edit-distance variant that **prefix-weights** matches.  \n"
            "Best for: finger-slip typos, doubled/dropped letters, transpositions.  \n"
            "⚠️ Weak on: abbreviations, merged words, reordered tokens."
        )
        with st.spinner("Scoring pairs with Jaro-Winkler…"):
            for i, j in candidates:
                jaro_map[(i, j)] = JaroWinkler.similarity(names[i], names[j])

        jaro_above = sum(1 for s in jaro_map.values() if s >= threshold)
        jw_unique = [
            (names[i], names[j], jaro_map[(i, j)], tfidf_map[(i, j)])
            for i, j in candidates
            if jaro_map[(i, j)] >= threshold and tfidf_map[(i, j)] < threshold
        ]
        report.update({"jaro_above": jaro_above, "jw_unique_examples": jw_unique[:8]})
        st.success(
            f"✓  **{jaro_above:,}** pairs above threshold  |  "
            f"**{len(jw_unique):,}** new pairs JW caught that TF-IDF missed"
        )

    # Step 3b — Token Jaccard ──────────────────────────────────────────────────
    jaccard_map = {}
    jac_threshold = round(threshold * 0.45, 3)
    report.update({"jaccard_above": 0, "jac_threshold": jac_threshold, "jac_unique_examples": []})

    if strategy in ("Token Jaccard", "Ensemble — OR of all three"):
        st.markdown("### Step 3b — Token Jaccard Similarity")
        st.caption(
            "Word-token overlap: `|A ∩ B| / |A ∪ B|`.  \n"
            "Best for: reordered tokens, partial names.  \n"
            f"Auto-scaled threshold: **{jac_threshold:.2f}** "
            f"(= {threshold:.2f} × 0.45, because word-overlap scores are naturally lower)."
        )
        tokenized = [set(n.lower().split()) for n in names]
        for i, j in candidates:
            a, b = tokenized[i], tokenized[j]
            u = a | b
            jaccard_map[(i, j)] = len(a & b) / len(u) if u else 0.0

        jaccard_above = sum(1 for s in jaccard_map.values() if s >= jac_threshold)
        jac_unique = [
            (names[i], names[j], jaccard_map[(i, j)], tfidf_map[(i, j)])
            for i, j in candidates
            if jaccard_map[(i, j)] >= jac_threshold and tfidf_map[(i, j)] < threshold
        ]
        report.update({"jaccard_above": jaccard_above, "jac_unique_examples": jac_unique[:8]})
        st.success(
            f"✓  **{jaccard_above:,}** pairs above auto-scaled threshold ({jac_threshold:.2f})  |  "
            f"**{len(jac_unique):,}** new pairs Jaccard caught that TF-IDF missed"
        )

    # Step 4 — Build graph ─────────────────────────────────────────────────────
    st.markdown("### Step 4 — Similarity Graph Construction")
    st.caption(
        "Each name = node. Edge added when similarity exceeds threshold.  \n"
        "**Ensemble uses OR logic**: any method crossing its threshold adds the edge."
    )
    G = nx.Graph()
    G.add_nodes_from(range(N))
    tfidf_edges = jaro_edges = jaccard_edges = 0

    for i, j in candidates:
        ts = tfidf_map.get((i, j), 0.0)
        js = jaro_map.get((i, j), 0.0)
        qs = jaccard_map.get((i, j), 0.0)
        if strategy == "TF-IDF char n-grams":
            link = ts >= threshold
        elif strategy == "Jaro-Winkler":
            link = js >= threshold
        elif strategy == "Token Jaccard":
            link = qs >= jac_threshold
        else:
            link = (ts >= threshold) or (js >= threshold) or (qs >= jac_threshold)
        if link:
            G.add_edge(i, j, weight=max(ts, js, qs))
            if ts >= threshold:     tfidf_edges   += 1
            if js >= threshold:     jaro_edges    += 1
            if qs >= jac_threshold: jaccard_edges += 1

    report.update({
        "tfidf_edges": tfidf_edges, "jaro_edges": jaro_edges,
        "jaccard_edges": jaccard_edges, "total_edges": G.number_of_edges(),
    })
    st.success(
        f"✓  **{G.number_of_edges():,}** edges  |  "
        f"TF-IDF: **{tfidf_edges:,}** · JW: **{jaro_edges:,}** · Jaccard: **{jaccard_edges:,}**"
    )

    # Step 5 — Connected components + confidence ───────────────────────────────
    st.markdown("### Step 5 — Connected Components & Confidence Scoring")
    st.caption(
        "Transitively linked names → one cluster.  \n"
        "**Confidence** = cosine similarity to cluster centroid (clustered rows)  \n"
        "or similarity to nearest neighbour (singletons)."
    )
    components = list(nx.connected_components(G))
    pred = np.zeros(N, dtype=int)
    for cid, comp in enumerate(components):
        for node in comp:
            pred[node] = cid

    nn_sim = sims[:, 1].copy()
    conf = np.zeros(N)
    for cid in np.unique(pred):
        mask = pred == cid
        vecs = dense[mask]
        if mask.sum() == 1:
            ni = int(np.where(mask)[0][0])
            conf[ni] = float(nn_sim[ni])
        else:
            centroid = vecs.mean(axis=0)
            nrm = np.linalg.norm(centroid)
            if nrm > 1e-10:
                centroid /= nrm
            conf[mask] = vecs @ centroid

    n_singletons = sum(1 for c in components if len(c) == 1)
    report.update({"n_clusters": len(components), "n_singletons": n_singletons})
    st.success(
        f"✓  **{len(components):,}** clusters  |  "
        f"**{n_singletons:,}** singletons  |  avg confidence **{conf.mean():.1%}**"
    )

    return pred.tolist(), conf.tolist(), dense, report


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Cluster Studio")
    st.caption("Group messy company names into clean clusters.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload your file", type=["xlsx", "xls", "csv"],
        help="Excel or CSV with at least one column of company names.",
    )

    raw_df = None
    if uploaded:
        raw_df = (pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv")
                  else pd.read_excel(uploaded))
        st.success(f"✓  {len(raw_df):,} rows · {raw_df.shape[1]} columns")

        name_col = st.selectbox(
            "Company name column", raw_df.columns.tolist(),
        )

        # ── LLM Canonicalisation ──────────────────────────────────────────────
        st.markdown("---")
        st.markdown("**🤖 LLM Canonicalisation** *(optional)*")

        llm_enabled = HAS_ANTHROPIC and st.toggle(
            "Resolve names with Claude",
            help="Sends unique raw names to Claude to predict the real company name. "
                 "Works best for Indian listed companies.",
        )

        if not HAS_ANTHROPIC:
            st.caption("Install `anthropic` to enable this feature.")

        if llm_enabled:
            api_key = st.text_input(
                "Anthropic API key",
                value=(st.secrets.get("ANTHROPIC_API_KEY", "")
                       if hasattr(st, "secrets") else
                       os.environ.get("ANTHROPIC_API_KEY", "")),
                type="password",
                placeholder="sk-ant-…",
            )
            llm_model = st.selectbox(
                "Model",
                ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"],
                help="Haiku is faster & cheaper. Sonnet is more accurate for ambiguous names.",
            )
            batch_size = st.slider("Names per API call", 20, 100, 50, 10)

            cluster_on = st.radio(
                "Cluster on",
                ["LLM canonical names", "Raw names", "Both (concatenated)"],
                help="LLM canonical = cleaner clusters. Raw = no API dependency. "
                     "Both = maximum signal.",
            )

            llm_btn = st.button("🤖 Canonicalise Names", use_container_width=True)

            if llm_btn:
                if not api_key:
                    st.error("Please enter your Anthropic API key.")
                else:
                    raw_names = raw_df[name_col].fillna("").astype(str).tolist()
                    unique_names = list(dict.fromkeys(raw_names))   # preserve order, dedupe

                    st.markdown(
                        f"Sending **{len(unique_names):,} unique names** "
                        f"to Claude in batches of {batch_size}…"
                    )
                    llm_map = llm_canonicalize(unique_names, api_key, llm_model, batch_size)
                    st.session_state.llm_map    = llm_map
                    st.session_state.name_col   = name_col
                    st.session_state.cluster_on = cluster_on
                    changed = sum(1 for r, c in llm_map.items() if r.strip().lower() != c.strip().lower())
                    st.success(
                        f"✓  {len(llm_map):,} unique names resolved  |  "
                        f"**{changed:,}** changed by LLM"
                    )

        else:
            cluster_on = "Raw names"

        # ── Clustering strategy ───────────────────────────────────────────────
        st.markdown("---")
        st.markdown("**Similarity strategy**")
        strategy = st.radio(
            "Strategy",
            ["TF-IDF char n-grams", "Jaro-Winkler",
             "Token Jaccard", "Ensemble — OR of all three"],
            captions=[
                "Typos · abbreviations · OCR noise",
                "Character edits · prefix matches",
                "Reordered tokens · partial names",
                "All of the above combined",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Parameters**")
        threshold = st.slider("Similarity threshold", 0.50, 0.99, 0.82, 0.01)
        top_k = st.slider("FAISS neighbours per row", 5, 50, 20, 5)

        st.markdown("")
        run_btn = st.button("▶  Run Clustering", type="primary", use_container_width=True)

        if run_btn:
            raw_names  = raw_df[name_col].fillna("").astype(str).tolist()
            llm_map    = st.session_state.llm_map
            cluster_on = st.session_state.cluster_on or "Raw names"

            # Build the names list that goes into clustering
            if llm_map and cluster_on == "LLM canonical names":
                cluster_names = [llm_map.get(n, n) for n in raw_names]
                col_label = "llm_canonical"
            elif llm_map and cluster_on == "Both (concatenated)":
                cluster_names = [f"{n} {llm_map.get(n, n)}" for n in raw_names]
                col_label = "raw + llm"
            else:
                cluster_names = raw_names
                col_label = "raw_name"

            with st.status("Running clustering pipeline…", expanded=True) as ps:
                pred, conf, dense, report = run_pipeline(
                    cluster_names, strategy, threshold, top_k
                )
                report["cluster_on"] = col_label
                report["llm_used"]   = llm_map is not None
                ps.update(
                    label=f"✓  Done — {report['n_clusters']:,} clusters",
                    state="complete", expanded=False,
                )

            result = raw_df.copy()
            result["cluster_id"]       = pred
            result["confidence"]       = [round(c, 4) for c in conf]
            result["confidence_pct"]   = [f"{c:.1%}" for c in conf]
            result["confidence_label"] = [conf_label(c) for c in conf]

            if llm_map:
                result["llm_canonical"] = [llm_map.get(n, n) for n in raw_names]

            sizes = Counter(pred)
            rank  = {cid: r for r, (cid, _) in enumerate(sizes.most_common())}
            result["cluster_id"] = result["cluster_id"].map(rank)
            result = result.sort_values(
                ["cluster_id", "confidence"], ascending=[True, False]
            ).reset_index(drop=True)

            st.session_state.results_df = result
            st.session_state.dense      = dense
            st.session_state.name_col   = name_col
            st.session_state.report     = report
            st.session_state.coords_2d  = None
            st.session_state.coords_idx = None
            st.rerun()

    st.markdown("---")
    st.caption("TF-IDF · FAISS · Jaro-Winkler · Token Jaccard · Claude API")


# ── Main ───────────────────────────────────────────────────────────────────────
df  = st.session_state.results_df
rep = st.session_state.report

if df is None:
    st.markdown("# 🔍 Cluster Studio")
    st.markdown("**Deduplicate & group messy Indian company names — now with LLM resolution.**")
    st.markdown("")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown("### 📤 Upload\nExcel or CSV with messy company names.")
    with c2: st.markdown("### 🤖 LLM Resolve\nClaude predicts the real company name from your messy input.")
    with c3: st.markdown("### 📐 TF-IDF\nChar n-grams handle typos, abbreviations, OCR noise.")
    with c4: st.markdown("### 📏 Edit dist\nJaro-Winkler catches finger-slip typos.")
    with c5: st.markdown("### 📥 Download\nClusters + confidence scores as Excel / CSV.")
    st.markdown("")
    st.info("👈  Upload a file in the sidebar to get started.")

    with st.expander("Expected file format"):
        st.markdown("""
Any Excel or CSV with at least one column of company names. All other columns pass through.

| company_name | state | revenue |
|---|---|---|
| TCS Ltd | MH | 25B |
| Tata Consultancy Srvcs | MH | 25B |
| Infssys Tech | KA | 16B |
| Infosys | KA | 16B |
        """)

else:
    nc  = st.session_state.name_col
    llm_map = st.session_state.llm_map

    # ── KPI strip ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Records",      f"{len(df):,}")
    k2.metric("Clusters Found",     f"{df['cluster_id'].nunique():,}")
    k3.metric("Avg Confidence",     f"{df['confidence'].mean():.1%}")
    k4.metric("High Confidence",    f"{(df['confidence_label']=='High').mean():.1%}")
    k5.metric("Singleton Clusters", f"{int((df.groupby('cluster_id').size()==1).sum()):,}")
    st.markdown("")

    # Build tab list dynamically
    tab_labels = ["📊 Overview"]
    if llm_map:
        tab_labels.append("🤖 LLM Names")
    tab_labels += ["🧪 Pipeline", "🗺️ Scatter Plot",
                   "🔎 Cluster Explorer", "📋 Data Table", "⬇️ Download"]

    tabs = st.tabs(tab_labels)
    t = {label: tab for label, tab in zip(tab_labels, tabs)}

    # ── OVERVIEW ───────────────────────────────────────────────────────────────
    with t["📊 Overview"]:
        cl, cr = st.columns(2)
        with cl:
            sizes_df = df.groupby("cluster_id").size().reset_index(name="members")
            fig = px.histogram(sizes_df, x="members", nbins=50,
                               title="Cluster Size Distribution",
                               color_discrete_sequence=["#818cf8"],
                               labels={"members": "Members per Cluster"})
            fig.update_layout(template="plotly_dark", bargap=0.06,
                              showlegend=False, yaxis_title="# Clusters")
            st.plotly_chart(fig, use_container_width=True)
        with cr:
            fig2 = px.histogram(df, x="confidence", nbins=50,
                                title="Confidence Distribution",
                                color_discrete_sequence=["#34d399"])
            fig2.update_layout(template="plotly_dark", bargap=0.06,
                               showlegend=False, yaxis_title="Count")
            st.plotly_chart(fig2, use_container_width=True)

        ca, cb = st.columns(2)
        with ca:
            lc = df["confidence_label"].value_counts().reset_index()
            lc.columns = ["Level", "Count"]
            fig3 = px.pie(lc, names="Level", values="Count", hole=0.45,
                          title="Confidence Breakdown", color="Level",
                          color_discrete_map={"High": "#10b981",
                                             "Medium": "#f59e0b", "Low": "#ef4444"})
            fig3.update_layout(template="plotly_dark")
            st.plotly_chart(fig3, use_container_width=True)
        with cb:
            st.markdown("#### Top 10 Largest Clusters")
            top10 = (
                df.groupby("cluster_id")
                .agg(members=("cluster_id", "count"),
                     avg_conf=("confidence", "mean"),
                     sample=(nc, lambda x: "  ·  ".join(x.astype(str).tolist()[:3])))
                .sort_values("members", ascending=False).head(10).reset_index()
            )
            top10["avg_conf"] = top10["avg_conf"].map(lambda v: f"{v:.1%}")
            top10.columns = ["Cluster", "Members", "Avg Confidence", "Sample Names"]
            st.dataframe(top10, use_container_width=True, hide_index=True)

    # ── LLM NAMES ──────────────────────────────────────────────────────────────
    if "🤖 LLM Names" in t:
        with t["🤖 LLM Names"]:
            raw_names_col = df[nc].astype(str).tolist()
            llm_col       = df["llm_canonical"].astype(str).tolist()

            n_changed  = sum(r.strip().lower() != c.strip().lower()
                             for r, c in zip(raw_names_col, llm_col))
            n_unique_r = df[nc].nunique()
            n_unique_c = df["llm_canonical"].nunique()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique raw names",       f"{n_unique_r:,}")
            m2.metric("Unique LLM canonical",   f"{n_unique_c:,}")
            m3.metric("Reduction",
                      f"{(1 - n_unique_c/max(n_unique_r, 1)):.1%}",
                      help="How many fewer unique names after LLM resolution")
            m4.metric("Rows changed by LLM",    f"{n_changed:,}")
            st.markdown("")

            # Top canonical names by frequency
            col_freq, col_tbl = st.columns([1, 2])
            with col_freq:
                freq = (df["llm_canonical"].value_counts()
                        .head(20).reset_index())
                freq.columns = ["Canonical Name", "Count"]
                fig_f = px.bar(freq, x="Count", y="Canonical Name",
                               orientation="h", title="Top 20 Canonical Names",
                               color_discrete_sequence=["#22d3ee"],
                               template="plotly_dark")
                fig_f.update_layout(yaxis={"categoryorder": "total ascending"},
                                    height=500, showlegend=False)
                st.plotly_chart(fig_f, use_container_width=True)

            with col_tbl:
                st.markdown("#### Raw → LLM Resolution (sample)")
                comp_df = df[[nc, "llm_canonical", "cluster_id", "confidence_pct"]].copy()
                comp_df["changed"] = comp_df[nc].str.strip().str.lower() != \
                                     comp_df["llm_canonical"].str.strip().str.lower()
                comp_df["changed"] = comp_df["changed"].map({True: "✓ changed", False: "—"})
                comp_df.columns = ["Raw Name", "LLM Canonical", "Cluster #",
                                   "Confidence", "Changed?"]
                st.dataframe(comp_df.head(200), use_container_width=True,
                             hide_index=True)

            # Spotlight: names that changed most
            st.markdown("#### 🔍 Interesting LLM Resolutions")
            st.caption("Rows where LLM made a significant correction (raw ≠ canonical).")
            changed_df = df[
                df[nc].str.strip().str.lower() != df["llm_canonical"].str.strip().str.lower()
            ][[nc, "llm_canonical", "cluster_id", "confidence_pct"]].copy()
            changed_df.columns = ["Raw Name", "LLM Canonical", "Cluster #", "Confidence"]
            st.dataframe(changed_df.head(100), use_container_width=True, hide_index=True)

    # ── PIPELINE REPORT ────────────────────────────────────────────────────────
    with t["🧪 Pipeline"]:
        strat_meta = {
            "TF-IDF char n-grams":        ("pill-blue",  "#818cf8"),
            "Jaro-Winkler":               ("pill-green", "#34d399"),
            "Token Jaccard":              ("pill-amber", "#f59e0b"),
            "Ensemble — OR of all three": ("pill-pink",  "#f472b6"),
        }
        pill_cls, color = strat_meta.get(rep["strategy"], ("pill-blue", "#818cf8"))

        meta_parts = [
            f"Strategy: <span class='pill {pill_cls}'>{rep['strategy']}</span>",
            f"Clustered on: <span class='pill pill-cyan'>{rep.get('cluster_on','raw_name')}</span>",
            f"Threshold: <code>{rep['threshold']:.2f}</code>",
        ]
        if rep.get("llm_used"):
            meta_parts.append("<span class='pill pill-cyan'>🤖 LLM enabled</span>")
        st.markdown("  ".join(meta_parts), unsafe_allow_html=True)
        st.markdown("")

        def step_card(icon, title, stat, desc):
            st.markdown(
                f"<div class='step-card'>"
                f"<div style='color:#818cf8;font-weight:600'>{icon} {title}</div>"
                f"<div style='color:#e2e8f0;font-size:.9rem;margin:4px 0'>{stat}</div>"
                f"<div style='color:#64748b;font-size:.82rem'>{desc}</div>"
                f"</div>", unsafe_allow_html=True
            )

        if rep.get("llm_used") and llm_map:
            n_uniq = len(llm_map)
            n_ch   = sum(1 for r, c in llm_map.items()
                         if r.strip().lower() != c.strip().lower())
            step_card("🤖", "Step 0 — LLM Canonicalisation",
                      f"{n_uniq:,} unique names sent to Claude  |  {n_ch:,} resolved/corrected",
                      "Raw names normalised by Claude before clustering. "
                      "Abbreviations, typos, and partial names resolved using LLM knowledge of Indian companies.")

        step_card("📐", "Step 1 — TF-IDF Vectorisation",
                  f"{rep['n_names']:,} names  →  {rep['n_features']:,} n-gram features",
                  "Character 2–4-gram TF-IDF. L2-normalised; dot product = cosine similarity.")
        step_card("🔍", "Step 2 — FAISS Candidate Search",
                  f"{rep['n_candidates']:,} candidate pairs  |  {rep['tfidf_above']:,} above threshold",
                  "Top-k ANN per name. Limits scoring to plausible pairs — not all N².")

        if rep.get("jaro_above", 0) or rep["strategy"] in ("Jaro-Winkler","Ensemble — OR of all three"):
            step_card("📏", "Step 3a — Jaro-Winkler",
                      f"{rep.get('jaro_above',0):,} pairs above threshold  |  "
                      f"{len(rep.get('jw_unique_examples',[]))} unique catches vs TF-IDF",
                      "Edit-distance with prefix weighting. Applied to FAISS candidates only.")
        if rep.get("jaccard_above", 0) or rep["strategy"] in ("Token Jaccard","Ensemble — OR of all three"):
            step_card("🔤", "Step 3b — Token Jaccard",
                      f"{rep.get('jaccard_above',0):,} pairs above {rep.get('jac_threshold','?'):.2f}  |  "
                      f"{len(rep.get('jac_unique_examples',[]))} unique catches vs TF-IDF",
                      f"Word-token overlap. Auto-threshold = {rep['threshold']:.2f} × 0.45.")
        step_card("🕸️", "Step 4 — Similarity Graph",
                  f"{rep['total_edges']:,} edges  |  "
                  f"TF-IDF: {rep['tfidf_edges']:,}  JW: {rep['jaro_edges']:,}  "
                  f"Jaccard: {rep['jaccard_edges']:,}",
                  "Ensemble OR logic: any method crossing threshold adds the edge.")
        step_card("🔗", "Step 5 — Connected Components",
                  f"{rep['n_clusters']:,} clusters  |  {rep['n_singletons']:,} singletons",
                  "Transitively linked names → one cluster. Confidence = cosine sim to centroid.")

        st.markdown("#### Edge Contributions by Strategy")
        edge_df = pd.DataFrame({
            "Strategy": ["TF-IDF", "Jaro-Winkler", "Token Jaccard"],
            "Edges":    [rep["tfidf_edges"], rep["jaro_edges"], rep["jaccard_edges"]],
            "Color":    ["#818cf8", "#34d399", "#f59e0b"],
        })
        fig_e = go.Figure(go.Bar(
            x=edge_df["Strategy"], y=edge_df["Edges"],
            marker_color=edge_df["Color"].tolist(),
            text=edge_df["Edges"], textposition="outside",
        ))
        fig_e.update_layout(template="plotly_dark", showlegend=False,
                            yaxis_title="Edges in graph", height=300)
        st.plotly_chart(fig_e, use_container_width=True)

        jw_ex  = rep.get("jw_unique_examples", [])
        jac_ex = rep.get("jac_unique_examples", [])
        if jw_ex or jac_ex:
            st.markdown("#### Pairs Caught by Extra Strategies (TF-IDF Missed These)")
            uc1, uc2 = st.columns(2)
            if jw_ex:
                with uc1:
                    st.markdown("**📏 Jaro-Winkler unique catches**")
                    jw_df = pd.DataFrame(jw_ex,
                                         columns=["Name A","Name B","JW Score","TF-IDF Score"])
                    jw_df[["JW Score","TF-IDF Score"]] = jw_df[["JW Score","TF-IDF Score"]].round(3)
                    st.dataframe(jw_df, use_container_width=True, hide_index=True)
            if jac_ex:
                with uc2:
                    st.markdown("**🔤 Token Jaccard unique catches**")
                    jac_df = pd.DataFrame(jac_ex,
                                          columns=["Name A","Name B","Jaccard","TF-IDF Score"])
                    jac_df[["Jaccard","TF-IDF Score"]] = jac_df[["Jaccard","TF-IDF Score"]].round(3)
                    st.dataframe(jac_df, use_container_width=True, hide_index=True)

    # ── SCATTER PLOT ───────────────────────────────────────────────────────────
    with t["🗺️ Scatter Plot"]:
        dense = st.session_state.dense
        s1, s2, s3 = st.columns([2, 2, 2])
        with s1:
            method = st.radio("Reduction", ["PCA", "t-SNE"], horizontal=True)
        with s2:
            max_pts = st.select_slider("Max points", [500,1000,2000,3000,5000], 2000)
        with s3:
            st.markdown("")
            if st.button("Compute Plot", type="primary"):
                with st.spinner(f"Running {method}…"):
                    coords, plot_idx = compute_2d(dense, method, max_pts)
                st.session_state.coords_2d  = coords
                st.session_state.coords_idx = plot_idx

        if st.session_state.coords_2d is not None:
            coords   = st.session_state.coords_2d
            plot_idx = st.session_state.coords_idx
            plot_df  = df.iloc[plot_idx].copy().reset_index(drop=True)
            plot_df["x"] = coords[:, 0]
            plot_df["y"] = coords[:, 1]
            top_cids = df.groupby("cluster_id").size().nlargest(20).index.tolist()
            plot_df["Cluster"] = plot_df["cluster_id"].apply(
                lambda c: f"Cluster {c}" if c in top_cids else "Other")

            hover = {nc: True, "cluster_id": True, "confidence_pct": True,
                     "x": False, "y": False}
            if "llm_canonical" in plot_df.columns:
                hover["llm_canonical"] = True

            fig_sc = px.scatter(plot_df, x="x", y="y", color="Cluster",
                                opacity=0.72, hover_data=hover,
                                title=f"2D Cluster Map ({method}) — {len(plot_df):,} points",
                                template="plotly_dark")
            fig_sc.update_traces(marker=dict(size=5))
            fig_sc.update_layout(height=600, legend_title="Cluster",
                                 xaxis_title="", yaxis_title="")
            st.plotly_chart(fig_sc, use_container_width=True)
        else:
            st.info("Click **Compute Plot** to generate the 2D visualisation.")

    # ── CLUSTER EXPLORER ───────────────────────────────────────────────────────
    with t["🔎 Cluster Explorer"]:
        sizes_map = df.groupby("cluster_id").size().sort_values(ascending=False)
        options   = [f"Cluster {c}  —  {sizes_map[c]} members" for c in sizes_map.index]
        sel       = st.selectbox("Select a cluster", options)
        sel_cid   = int(sel.split()[1])
        cdf       = df[df["cluster_id"] == sel_cid].copy().reset_index(drop=True)

        ea, eb, ec = st.columns(3)
        ea.metric("Members", len(cdf))
        eb.metric("Avg Confidence", f"{cdf['confidence'].mean():.1%}")
        ec.metric("Range",
                  f"{cdf['confidence'].min():.1%} – {cdf['confidence'].max():.1%}")
        st.markdown("")

        if len(cdf) > 1:
            fig_b = px.bar(cdf.sort_values("confidence"), x="confidence", y=nc,
                           orientation="h", color="confidence",
                           color_continuous_scale="Teal", title="Member Confidence",
                           template="plotly_dark", range_color=[0, 1])
            fig_b.update_layout(showlegend=False, coloraxis_showscale=False,
                                height=max(220, len(cdf) * 32),
                                yaxis_title="", xaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_b, use_container_width=True)

        disp_cols = [c for c in cdf.columns if c != "confidence_pct"]
        st.dataframe(
            cdf[disp_cols], use_container_width=True, hide_index=True,
            column_config={
                "cluster_id": st.column_config.NumberColumn("Cluster #"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=1, format="%.1%"),
                "confidence_label": st.column_config.TextColumn("Level"),
            },
        )

    # ── DATA TABLE ─────────────────────────────────────────────────────────────
    with t["📋 Data Table"]:
        f1, f2, f3 = st.columns([3, 2, 2])
        with f1:
            search = st.text_input("Search", placeholder="Filter by name…")
        with f2:
            cf = st.selectbox("Confidence level", ["All","High","Medium","Low"])
        with f3:
            sort_col = st.selectbox("Sort by", ["cluster_id","confidence", nc])

        filt = df.copy()
        if search:
            filt = filt[filt[nc].astype(str).str.contains(search, case=False, na=False)]
        if cf != "All":
            filt = filt[filt["confidence_label"] == cf]
        filt = filt.sort_values(sort_col, ascending=(sort_col == "cluster_id"))
        st.caption(f"Showing {len(filt):,} of {len(df):,} rows")
        disp = [c for c in filt.columns if c != "confidence_pct"]
        st.dataframe(
            filt[disp], use_container_width=True, hide_index=True,
            column_config={
                "cluster_id": st.column_config.NumberColumn("Cluster #"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=1, format="%.1%"),
                "confidence_label": st.column_config.TextColumn("Level"),
            },
        )

    # ── DOWNLOAD ───────────────────────────────────────────────────────────────
    with t["⬇️ Download"]:
        st.markdown("### Export Results")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.markdown("#### 📄 Full Results")
            st.markdown("Every row with cluster ID, LLM canonical (if used), confidence.")
            st.download_button("⬇️  Excel (.xlsx)", data=to_excel(df),
                               file_name="clustered_results.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.download_button("⬇️  CSV", data=df.to_csv(index=False),
                               file_name="clustered_results.csv", mime="text/csv")
        with dl2:
            st.markdown("#### 🗂️ Cluster Summary")
            st.markdown("One row per cluster — count, avg confidence, representative name.")
            agg_col = "llm_canonical" if "llm_canonical" in df.columns else nc
            summary = (
                df.groupby("cluster_id")
                .agg(member_count=("cluster_id","count"),
                     avg_confidence=("confidence","mean"),
                     representative=(agg_col,"first"),
                     all_names=(nc, lambda x: " | ".join(x.astype(str).tolist()[:10])))
                .reset_index()
            )
            summary["avg_confidence"] = summary["avg_confidence"].round(4)
            st.download_button("⬇️  Summary Excel", data=to_excel(summary),
                               file_name="cluster_summary.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.download_button("⬇️  Summary CSV", data=summary.to_csv(index=False),
                               file_name="cluster_summary.csv", mime="text/csv")
