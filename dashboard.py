import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import numpy as np

from simulator_engine import SimulatorEngine
from predictor import DeadlockPredictor


# =====================================
# Page Setup
# =====================================

st.set_page_config(
    page_title="ML Deadlock Detection Portal",
    layout="wide"
)

st.title("🧠 ML-Based Deadlock Detection Portal")

st.write("Simulation + Manual Deadlock Analysis")

# =====================================
# Mode Selection
# =====================================

mode = st.radio(
    "Select Mode",
    ["Simulation Mode", "Manual Input Mode"],
    horizontal=True
)

# =====================================
# Sidebar Controls
# =====================================

st.sidebar.header("Controls")

show_graph = st.sidebar.checkbox("Show Wait-For Graph", True)

# =====================================
# Load Predictor Once
# =====================================

@st.cache_resource
def load_predictor():
    return DeadlockPredictor()

predictor = load_predictor()

# =====================================
# -------- SIMULATION MODE ----------
# =====================================

if mode == "Simulation Mode":

    st.subheader("🎲 Random System Simulation")

    n_proc = st.sidebar.slider("Processes", 3, 10, 5)
    n_res = st.sidebar.slider("Resources", 2, 6, 3)
    max_inst = st.sidebar.slider("Max Instances", 2, 8, 5)

    if st.button("Generate Simulation Snapshot"):

        sim = SimulatorEngine(n_proc, n_res, max_inst)
        total, alloc, req, avail = sim.generate_snapshot()

        result = predictor.predict_from_snapshot(
            total, alloc, req, avail
        )

        st.session_state["graph"] = result["graph"]
        st.session_state["cycle"] = result["cycle"]

        # -------- display matrices --------

        c1, c2 = st.columns(2)

        with c1:
            st.write("### Total Resources")
            st.write(list(total))

            st.write("### Available")
            st.write(list(avail))

        with c2:
            st.write("### Allocation Matrix")
            st.dataframe(pd.DataFrame(alloc))

            st.write("### Request Matrix")
            st.dataframe(pd.DataFrame(req))

        # -------- results --------

        st.divider()
        st.subheader("Prediction Results")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "ML Probability",
            f'{result["ml_deadlock_probability"]:.2f}'
        )

        r2.metric(
            "ML Prediction",
            "DEADLOCK" if result["ml_prediction"] else "SAFE"
        )

        r3.metric(
            "Classical Detection",
            "DEADLOCK" if result["classical_deadlock"] else "SAFE"
        )

# =====================================
# -------- MANUAL MODE ----------
# =====================================

if mode == "Manual Input Mode":

    st.subheader("🧮 Manual Deadlock Checking")

    n_proc = st.number_input("Processes", 2, 10, 3)
    n_res = st.number_input("Resources", 1, 6, 2)

    st.write("Enter Total Resources (comma separated)")
    total_str = st.text_input("Example: 3,2", "3,2")

    st.write("Allocation Matrix Rows")

    alloc_rows = []
    for i in range(n_proc):
        alloc_rows.append(
            st.text_input(f"P{i}", "0,0", key=f"a{i}")
        )

    st.write("Request Matrix Rows")

    req_rows = []
    for i in range(n_proc):
        req_rows.append(
            st.text_input(f"P{i}", "0,0", key=f"r{i}")
        )

    if st.button("Analyze Manual State"):

        try:

            total = np.array(
                [int(x) for x in total_str.split(",")]
            )

            alloc = np.array([
                [int(x) for x in row.split(",")]
                for row in alloc_rows
            ])

            req = np.array([
                [int(x) for x in row.split(",")]
                for row in req_rows
            ])

            avail = total - alloc.sum(axis=0)

            result = predictor.predict_from_snapshot(
                total, alloc, req, avail
            )

            st.success("Analysis Complete")

            st.write("Available:", list(avail))
            st.dataframe(alloc, use_container_width=True)
            st.dataframe(req, use_container_width=True)

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "ML Probability",
                f'{result["ml_deadlock_probability"]:.2f}'
            )

            r2.metric(
                "ML Prediction",
                "DEADLOCK" if result["ml_prediction"] else "SAFE"
            )

            r3.metric(
                "Classical Detection",
                "DEADLOCK" if result["classical_deadlock"] else "SAFE"
            )

            st.session_state["graph"] = result["graph"]
            st.session_state["cycle"] = result["cycle"]

        except Exception as e:
            st.error(f"Input error: {e}")

# =====================================
# -------- GRAPH DISPLAY ----------
# =====================================

if show_graph and "graph" in st.session_state:

    st.subheader("🔗 Wait-For Graph")

    G = st.session_state["graph"]
    cycle = st.session_state.get("cycle")

    fig, ax = plt.subplots()

    pos = nx.spring_layout(G)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=2000,
        ax=ax
    )

    if cycle:
        edges = [(u, v) for u, v, *_ in cycle]
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=edges,
            width=3,
            ax=ax
        )

    st.pyplot(fig)
