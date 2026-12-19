"""Create independent, connected, unweighted block graphs and training labels."""
import json
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
DATA = ROOT / "graphs.npz"
OUT = ROOT / "results"


def classic(adj, seed):
    graph = nx.from_numpy_array(adj)
    left, right = nx.community.kernighan_lin_bisection(graph, seed=seed, max_iter=10)
    anchor = int(adj.sum(1).argmax())
    chosen = left if anchor in left else right
    return np.array([i in chosen for i in range(len(adj))], dtype=np.float32)


def generate(seed, count, n, inside, outside, seen):
    rng = np.random.default_rng(seed)
    graphs = []
    while len(graphs) < count:
        # Vary the latent block sizes and shuffle node IDs independently.
        block = rng.permutation(n) < rng.integers(3*n//8, n//2 + 1)
        probs = np.where(block[:, None] == block[None, :], inside, outside)
        upper = np.triu(rng.random((n, n)) < probs, k=1)
        adj = (upper | upper.T).astype(np.float32)
        key = adj.tobytes()
        if key not in seen and nx.is_connected(nx.from_numpy_array(adj)):
            graphs.append(adj)
            seen.add(key)
    return np.stack(graphs)


def prepare():
    seen = set()
    arrays = {name: generate(*params, seen) for name, params in CFG["splits"].items()}
    arrays["labels"] = np.stack([classic(a, 9000 + i) for i, a in enumerate(arrays["train"])])
    np.savez_compressed(DATA, **arrays)
    print("Saved", {key: values.shape for key, values in arrays.items()})


if __name__ == "__main__":
    prepare()
