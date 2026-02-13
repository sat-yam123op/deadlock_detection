import networkx as nx
import numpy as np


def build_wait_for_graph(allocation: np.ndarray,
                         request: np.ndarray,
                         available: np.ndarray) -> nx.DiGraph:
    """
    Build Wait-For Graph from matrices.

    Node = Process Pi
    Edge Pi -> Pj means Pi waits for resource held by Pj
    """

    n_proc, n_res = allocation.shape

    G = nx.DiGraph()

    # add process nodes
    for p in range(n_proc):
        G.add_node(f"P{p}")

    # build edges
    for i in range(n_proc):
        for r in range(n_res):

            if request[i, r] > 0 and available[r] == 0:

                # find holders of resource r
                holders = np.where(allocation[:, r] > 0)[0]

                for j in holders:
                    if j != i:
                        G.add_edge(f"P{i}", f"P{j}", resource=f"R{r}")

    return G


# ---------------------------------
# Quick test mode
# ---------------------------------
if __name__ == "__main__":
    from simulator_engine import SimulatorEngine

    sim = SimulatorEngine(4, 3, 4, seed=1)
    total, alloc, req, avail = sim.generate_snapshot()

    G = build_wait_for_graph(alloc, req, avail)

    print("Allocation:\n", alloc)
    print("\nRequest:\n", req)
    print("\nAvailable:", avail)

    print("\nWait-For Edges:")
    for e in G.edges(data=True):
        print(e)
