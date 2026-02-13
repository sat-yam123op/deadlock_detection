import numpy as np


class SimulatorEngine:
    """
    Generates synthetic OS resource allocation snapshots
    for deadlock simulation.
    """

    def __init__(
        self,
        num_processes: int,
        num_resources: int,
        max_instances_per_resource: int = 5,
        seed: int | None = None
    ):
        self.n_proc = num_processes
        self.n_res = num_resources
        self.max_instances = max_instances_per_resource

        if seed is not None:
            np.random.seed(seed)

    # -----------------------------
    # Resource generation
    # -----------------------------
    def generate_total_resources(self):
        """Generate total instances per resource type."""
        return np.random.randint(
            1,
            self.max_instances + 1,
            size=self.n_res
        )

    # -----------------------------
    # Allocation matrix
    # -----------------------------
    def generate_allocation_matrix(self, total_resources):
        """
        Generate allocation matrix such that
        per-resource allocation never exceeds total.
        """
        alloc = np.zeros((self.n_proc, self.n_res), dtype=int)

        for r in range(self.n_res):
            remaining = int(total_resources[r])

            for p in range(self.n_proc):
                if remaining <= 0:
                    break

                give = np.random.randint(0, remaining + 1)
                alloc[p, r] = give
                remaining -= give

        return alloc

    # -----------------------------
    # Available vector
    # -----------------------------
    def compute_available(self, total_resources, allocation):
        """Compute currently available resources."""
        return total_resources - allocation.sum(axis=0)

    # -----------------------------
    # Request matrix
    # -----------------------------
    def generate_request_matrix(self, total_resources, allocation):
        """
        Generate request matrix.
        Request ≤ remaining possible need.
        """
        req = np.zeros_like(allocation)

        for p in range(self.n_proc):
            for r in range(self.n_res):
                max_need = total_resources[r] - allocation[p, r]
                if max_need > 0:
                    req[p, r] = np.random.randint(0, max_need + 1)

        return req

    # -----------------------------
    # Snapshot builder
    # -----------------------------
    def generate_snapshot(self):
        """
        Generate full system snapshot.
        Returns:
            total_resources
            allocation_matrix
            request_matrix
            available_vector
        """
        total = self.generate_total_resources()
        alloc = self.generate_allocation_matrix(total)
        avail = self.compute_available(total, alloc)
        req = self.generate_request_matrix(total, alloc)

        return total, alloc, req, avail


# ---------------------------------
# Quick test run
# ---------------------------------
if __name__ == "__main__":
    sim = SimulatorEngine(4, 3, 5, seed=42)

    total, alloc, req, avail = sim.generate_snapshot()

    print("Total Resources:", total)
    print("\nAllocation Matrix:\n", alloc)
    print("\nRequest Matrix:\n", req)
    print("\nAvailable:", avail)
