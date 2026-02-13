import networkx as nx


def detect_deadlock(G: nx.DiGraph):
    """
    Detect deadlock by checking cycle in wait-for graph.

    Returns:
        deadlock (bool)
        cycle_edges (list or None)
    """

    try:
        cycle = nx.find_cycle(G, orientation="original")
        return True, cycle

    except nx.NetworkXNoCycle:
        return False, None


def deadlock_nodes(G: nx.DiGraph):
    """
    Return set of nodes involved in cycles (if any).
    Useful for highlighting in dashboard later.
    """
    cycles = list(nx.simple_cycles(G))

    nodes = set()
    for c in cycles:
        for n in c:
            nodes.add(n)

    return nodes


# ---------------------------------
# Quick test mode
# ---------------------------------
if __name__ == "__main__":
    from simulator_engine import SimulatorEngine
    from graph_builder import build_wait_for_graph

    sim = SimulatorEngine(4, 3, 4)
    total, alloc, req, avail = sim.generate_snapshot()

    G = build_wait_for_graph(alloc, req, avail)

    deadlock, cycle = detect_deadlock(G)

    print("Edges:", list(G.edges()))

    if deadlock:
        print("\n⚠️ Deadlock detected")
        print("Cycle edges:", cycle)
        print("Deadlock nodes:", deadlock_nodes(G))
    else:
        print("\n✅ No deadlock")
