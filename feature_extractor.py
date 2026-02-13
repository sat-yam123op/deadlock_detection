import numpy as np
import networkx as nx


def extract_features(total_resources: np.ndarray,
                     allocation: np.ndarray,
                     request: np.ndarray,
                     available: np.ndarray,
                     G: nx.DiGraph) -> list:
    """
    Convert system snapshot into ML feature vector.
    """

    n_proc, n_res = allocation.shape

    # -------------------------
    # Matrix-based features
    # -------------------------
    total_alloc = int(allocation.sum())
    total_req = int(request.sum())

    total_capacity = int(total_resources.sum())
    utilization = total_alloc / (total_capacity + 1e-6)

    zero_available = int(np.sum(available == 0))

    # -------------------------
    # Graph-based features
    # -------------------------
    num_edges = G.number_of_edges()

    if n_proc > 1:
        density = num_edges / (n_proc * (n_proc - 1))
    else:
        density = 0.0

    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]

    max_in = max(in_degrees) if in_degrees else 0
    max_out = max(out_degrees) if out_degrees else 0

    scc_count = nx.number_strongly_connected_components(G)

    features = [
        n_proc,           # f1
        n_res,            # f2
        total_alloc,      # f3
        total_req,        # f4
        utilization,      # f5
        zero_available,   # f6
        num_edges,        # f7
        density,          # f8
        max_in,           # f9
        max_out,          # f10
        scc_count         # f11
    ]

    return features


def feature_names():
    return [
        "num_processes",
        "num_resources",
        "total_allocated",
        "total_requested",
        "utilization",
        "zero_available_resources",
        "wait_edges",
        "graph_density",
        "max_in_degree",
        "max_out_degree",
        "scc_count"
    ]


# ---------------------------------
# Quick test mode
# ---------------------------------
if __name__ == "__main__":
    from simulator_engine import SimulatorEngine
    from graph_builder import build_wait_for_graph

    sim = SimulatorEngine(5, 3, 5)
    total, alloc, req, avail = sim.generate_snapshot()

    G = build_wait_for_graph(alloc, req, avail)

    feats = extract_features(total, alloc, req, avail, G)

    print("Features:")
    for name, val in zip(feature_names(), feats):
        print(f"{name}: {val}")
