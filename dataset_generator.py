import numpy as np
import pandas as pd

from simulator_engine import SimulatorEngine
from graph_builder import build_wait_for_graph
from deadlock_checker import detect_deadlock
from feature_extractor import extract_features, feature_names


def generate_dataset(num_samples: int = 2000,
                     out_file: str = "deadlock_dataset.csv"):

    rows = []

    print(f"Generating {num_samples} samples...\n")

    for i in range(num_samples):

        # vary system size for diversity
        n_proc = np.random.randint(3, 9)
        n_res = np.random.randint(2, 6)

        sim = SimulatorEngine(
            num_processes=n_proc,
            num_resources=n_res,
            max_instances_per_resource=6
        )

        total, alloc, req, avail = sim.generate_snapshot()

        G = build_wait_for_graph(alloc, req, avail)

        deadlock, _ = detect_deadlock(G)

        feats = extract_features(total, alloc, req, avail, G)

        row = feats + [int(deadlock)]
        rows.append(row)

        if (i + 1) % 200 == 0:
            print(f"Generated {i+1} samples")

    cols = feature_names() + ["label"]

    df = pd.DataFrame(rows, columns=cols)

    df.to_csv(out_file, index=False)

    print("\nDataset saved to:", out_file)

    print("\nClass balance:")
    print(df["label"].value_counts())

    return df


# ---------------------------------
# Run mode
# ---------------------------------
if __name__ == "__main__":
    generate_dataset(3000)
