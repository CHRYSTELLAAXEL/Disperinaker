# app.py
import os
import io
from typing import Tuple, Dict, List, Optional

import pandas as pd
import numpy as np
import streamlit as st
import networkx as nx
from networkx.algorithms import community as nx_community
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# ---------------------------
# Config / Page
# ---------------------------
st.set_page_config(page_title="Instagram Comment SNA", layout="wide")
st.title("Instagram Comment SNA — Dashboard")
st.caption("Menggunakan file lokal: `comments1.csv` (letakkan di folder yang sama dengan app.py)")

# ---------------------------
# Helpers: column inference
# ---------------------------
def infer_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Cari kolom username, reply_to (username yang direply), text, timestamp.
    Kembalikan dict dengan nama kolom yang ditemui (atau None).
    """
    cols = [c.lower() for c in df.columns]
    res = {'username': None, 'reply_to': None, 'text': None, 'timestamp': None}
    # kandidat untuk masing-masing
    candidates = {
        'username': ['username', 'user', 'from', 'from_user', 'author', 'owner'],
        'reply_to': ['reply_to', 'reply_to_username', 'in_reply_to', 'reply_user', 'reply'],
        'text': ['comment', 'text', 'comment_text', 'message', 'body'],
        'timestamp': ['created_at', 'timestamp', 'date', 'time']
    }
    for target, keys in candidates.items():
        for k in keys:
            if k in cols:
                # ambil original column name (case sensitive)
                orig = df.columns[cols.index(k)]
                res[target] = orig
                break
    return res

# ---------------------------
# Data loading (local file)
# ---------------------------
@st.cache_data
def load_data_from_local(path: str = "comments1.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File '{path}' tidak ditemukan di folder kerja.")
    # coba beberapa pembacaan untuk memastikan robust
    try:
        df = pd.read_csv(path, sep=None, engine="python")
        if df.shape[1] == 0:
            raise pd.errors.EmptyDataError
        return df
    except Exception:
        try:
            df = pd.read_csv(path, encoding="latin1")
            return df
        except Exception:
            try:
                df = pd.read_excel(path)
                return df
            except Exception as e:
                raise ValueError(f"Gagal membaca file: {e}")

# ---------------------------
# Preprocessing
# ---------------------------
def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    df = df.copy()
    colmap = infer_columns(df)
    # Normalisasi column names minimal
    # Pastikan username dan reply_to ada; kalau tidak, buat dummy
    if colmap['username'] is None:
        # coba cari kolom yang terlihat seperti username (contains 'name' or 'user')
        for c in df.columns:
            if 'name' in c.lower() or 'user' in c.lower():
                colmap['username'] = c
                break
    if colmap['reply_to'] is None:
        # Jika tidak ada reply_to, coba buat kolom kosong (artinya tidak ada reply relation)
        df['__reply_to__'] = np.nan
        colmap['reply_to'] = '__reply_to__'
    # Text
    if colmap['text'] is None:
        # fallback: gabungkan semua kolom kecuali username/reply/timestamp
        candidates = [c for c in df.columns if c not in (colmap['username'], colmap['reply_to'], colmap['timestamp'])]
        if candidates:
            df['__comment_text__'] = df[candidates].astype(str).agg(' '.join, axis=1)
            colmap['text'] = '__comment_text__'
        else:
            df['__comment_text__'] = ""
            colmap['text'] = '__comment_text__'
    # Fill NaNs in username -> drop rows tanpa username
    if colmap['username'] is None:
        # cannot proceed well without username; create index-based usernames
        df['__username__'] = df.index.map(lambda i: f"user_{i}")
        colmap['username'] = '__username__'
    df[colmap['username']] = df[colmap['username']].astype(str).str.strip()
    # reply_to might be numeric id or username; convert to string and strip
    df[colmap['reply_to']] = df[colmap['reply_to']].astype(str).replace({'nan': ''}).str.strip()
    # Remove empty username rows
    df = df[df[colmap['username']].notna() & (df[colmap['username']] != '')].reset_index(drop=True)
    return df, colmap

# ---------------------------
# Graph building
# ---------------------------
def build_reply_graph(df: pd.DataFrame, colmap: Dict[str, str]) -> nx.DiGraph:
    """
    Membuat directed graph: edge from commenter -> reply_to (jika reply_to tersedia).
    Jika reply_to kosong, tidak menambah edge (atau bisa connect ke post owner).
    """
    G = nx.DiGraph()
    uname_col = colmap['username']
    reply_col = colmap['reply_to']

    # Tambahkan semua users sebagai nodes (even if no edges)
    users = pd.concat([df[uname_col], df[reply_col]]).dropna().unique()
    users = [u for u in users if str(u).strip() != '' and str(u).lower() != 'nan']
    G.add_nodes_from(users)

    # Buat edges
    for _, row in df.iterrows():
        u = str(row[uname_col]).strip()
        v = str(row[reply_col]).strip()
        if v and v.lower() != 'nan' and v != '':
            # increment edge weight for repeated replies
            if G.has_edge(u, v):
                G[u][v]['weight'] += 1
            else:
                G.add_edge(u, v, weight=1)
    return G

# ---------------------------
# Network metrics & centralities
# ---------------------------
def compute_global_metrics(G: nx.DiGraph) -> Dict[str, float]:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    dens = nx.density(G)
    try:
        avg_deg = float(np.mean([d for _, d in G.degree()])) if n > 0 else 0.0
    except Exception:
        avg_deg = 0.0
    # connected components on undirected version
    und = G.to_undirected()
    components = list(nx.connected_components(und)) if n > 0 else []
    num_components = len(components)
    largest_cc = max([len(c) for c in components]) if components else 0
    return {
        "nodes": n,
        "edges": m,
        "density": dens,
        "avg_degree": avg_deg,
        "num_components": num_components,
        "largest_component_size": largest_cc
    }

def compute_centralities(G: nx.DiGraph) -> pd.DataFrame:
    # degrees
    deg = dict(G.degree())
    indeg = dict(G.in_degree())
    outdeg = dict(G.out_degree())
    # closeness, betweenness on undirected/weak version may be more stable
    try:
        clos = nx.closeness_centrality(G)
    except Exception:
        clos = {n: 0.0 for n in G.nodes()}
    try:
        bet = nx.betweenness_centrality(G)
    except Exception:
        bet = {n: 0.0 for n in G.nodes()}
    # eigenvector (may fail for directed; use undirected)
    try:
        eig = nx.eigenvector_centrality_numpy(G.to_undirected())
    except Exception:
        eig = {n: 0.0 for n in G.nodes()}

    rows = []
    for n in G.nodes():
        rows.append({
            "node": n,
            "degree": deg.get(n, 0),
            "in_degree": indeg.get(n, 0),
            "out_degree": outdeg.get(n, 0),
            "closeness": clos.get(n, 0.0),
            "betweenness": bet.get(n, 0.0),
            "eigenvector": eig.get(n, 0.0),
            "pagerank": nx.pagerank(G).get(n, 0.0) if G.number_of_nodes() > 0 else 0.0
        })
    df = pd.DataFrame(rows).sort_values("degree", ascending=False).reset_index(drop=True)
    return df

# ---------------------------
# Community detection (label propagation)
# ---------------------------
def detect_communities(G: nx.DiGraph) -> Dict[int, List[str]]:
    und = G.to_undirected()
    # label_propagation_communities returns generator of sets
    try:
        comms = list(nx_community.label_propagation_communities(und))
    except Exception:
        comms = [set(und.nodes())] if und.number_of_nodes() > 0 else []
    # convert to dict id -> list
    return {i: list(c) for i, c in enumerate(sorted(comms, key=lambda x: -len(x)))}

# ---------------------------
# Visualisasi
# ---------------------------
def draw_network_matplotlib(G: nx.Graph, title: str = "Graph", figsize=(10, 6), k=None):
    plt.figure(figsize=figsize)
    pos = nx.spring_layout(G, k=k or 0.5, seed=42)
    sizes = [max(50, G.degree(n) * 50) for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=sizes, alpha=0.8)
    nx.draw_networkx_edges(G, pos, alpha=0.4, arrows=True, arrowstyle='->', arrowsize=10)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.title(title)
    plt.axis('off')
    st.pyplot(plt.gcf())
    plt.clf()

def network_plotly(G: nx.DiGraph, top_n: int = 100) -> go.Figure:
    # For interactive, show top_n nodes by degree (to keep plot manageable)
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_n]
    nodes_to_show = set([n for n, _ in sorted_nodes])
    subG = G.subgraph(nodes_to_show).copy()
    # positions
    pos = nx.spring_layout(subG, seed=42)
    edge_x = []
    edge_y = []
    for e in subG.edges():
        x0, y0 = pos[e[0]]
        x1, y1 = pos[e[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=0.5), hoverinfo='none')

    node_x = []
    node_y = []
    hover = []
    size = []
    for n in subG.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        hover.append(f"{n}<br>deg: {subG.degree(n)}")
        size.append(max(10, subG.degree(n) * 5))

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text', text=[n for n in subG.nodes()],
        hovertext=hover, hoverinfo="text", marker=dict(size=size, line_width=1)
    )

    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(showlegend=False, hovermode='closest',
                                     margin=dict(b=20,l=5,r=5,t=40)))
    return fig

# ---------------------------
# Main: load and present
# ---------------------------
def main():
    st.sidebar.header("Pengaturan")
    data_path = st.sidebar.text_input("Path file lokal (CSV/Excel)", value="comments_1.csv")
    show_matplotlib = st.sidebar.checkbox("Tampilkan full network (matplotlib)", value=True)
    top_n_plot = st.sidebar.slider("Top N nodes untuk Plotly", min_value=20, max_value=500, value=150, step=10)
    top_k_table = st.sidebar.slider("Top K untuk tabel centrality", min_value=5, max_value=100, value=15, step=5)

    # Load
    try:
        df = load_data_from_local(data_path)
    except Exception as e:
        st.error(f"Gagal memuat file: {e}")
        st.stop()

    st.subheader("Preview Data")
    st.dataframe(df.head(10))

    # Preprocess & infer columns
    df_clean, colmap = preprocess(df)
    st.markdown("**Kolom terdeteksi**:")
    st.write(colmap)

    # Build graph
    G = build_reply_graph(df_clean, colmap)
    metrics = compute_global_metrics(G)
    st.subheader("Global Network Metrics")
    cols = st.columns(6)
    cols[0].metric("Nodes", metrics["nodes"])
    cols[1].metric("Edges", metrics["edges"])
    cols[2].metric("Density", f"{metrics['density']:.6f}")
    cols[3].metric("Avg Degree", f"{metrics['avg_degree']:.2f}")
    cols[4].metric("Components", metrics["num_components"])
    cols[5].metric("Largest CC", metrics["largest_component_size"])

    # Centralities
    st.subheader("Centrality Measures")
    cent_df = compute_centralities(G)
    st.dataframe(cent_df.head(top_k_table))

    st.markdown("**Top K (by degree)**")
    st.table(cent_df.head(top_k_table)[["node","degree","in_degree","out_degree","pagerank"]])

    # Communities
    st.subheader("Community Detection (Label Propagation on undirected)")
    comms = detect_communities(G)
    comm_summary = [{"community": k, "size": len(v)} for k, v in comms.items()]
    st.table(pd.DataFrame(comm_summary).sort_values("size", ascending=False).head(20))

    # Interactive visualizations
    st.subheader("Network Visualization")
    if show_matplotlib:
        st.markdown("**Full Graph (matplotlib)** — hanya direkomendasikan untuk graph ukuran sedang")
        # Limit drawing if too big
        if G.number_of_nodes() > 500:
            st.info("Graph besar — menampilkan subgraph top 500 nodes by degree.")
            # draw subgraph
            deg_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:500]
            nodes_show = [n for n,_ in deg_sorted]
            draw_network_matplotlib(G.subgraph(nodes_show), title="Top 500 by degree")
        else:
            draw_network_matplotlib(G, title="Full Graph")

    st.markdown("**Interactive Plot (Plotly)**")
    fig = network_plotly(G, top_n=top_n_plot)
    st.plotly_chart(fig, use_container_width=True)

    # Ego / Node detail
    st.subheader("Node / Ego Analysis")
    node_sel = st.selectbox("Pilih node untuk melihat ego network & comments", options=sorted(G.nodes()), index=0 if G.number_of_nodes()>0 else None)
    if node_sel:
        # show ego graph
        ego = nx.ego_graph(G.to_undirected(), node_sel, radius=1)
        st.markdown(f"**Ego network of {node_sel}** — nodes: {ego.number_of_nodes()}, edges: {ego.number_of_edges()}")
        draw_network_matplotlib(ego, title=f"Ego: {node_sel}", figsize=(6,4), k=0.3)
        # show comments posted by node
        uname = colmap['username']
        textcol = colmap['text']
        node_comments = df_clean[df_clean[uname] == node_sel][[uname, textcol]]
        st.markdown(f"Comments by **{node_sel}** (sample)")
        st.write(node_comments.head(20))

    # Optional export centrality
    st.subheader("Export")
    if st.button("Download centrality CSV"):
        csv = cent_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", data=csv, file_name="centrality.csv", mime="text/csv")

    st.info("Selesai. Jika kolom username/reply tidak terdeteksi dengan benar, sesuaikan nama file atau kolom di file Anda.")

