"""Independently check every partition, split and optional replay."""
import csv
import numpy as np
import networkx as nx
from data import CFG, DATA, OUT


def records(folder):
    with (folder / "episodes.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            yield (r["method"], int(r["seed"]), float(r["weight"]), r["suite"], int(r["graph"])), r


def verify():
    arrays = dict(np.load(DATA))
    seen = set()
    for suite, (_, count, n, _, _) in CFG["splits"].items():
        assert arrays[suite].shape == (count, n, n)
        for adj in arrays[suite]:
            assert (adj == adj.T).all() and not adj.diagonal().any()
            assert nx.is_connected(nx.from_numpy_array(adj)) and adj.tobytes() not in seen
            seen.add(adj.tobytes())
    original = {}
    for key, row in records(OUT):
        name, seed, weight, suite, graph = key
        assert key not in original
        original[key] = row["partition"]
        adj = arrays[suite][graph]
        labels = np.array(list(row["partition"]), dtype=int)
        assert len(labels) == len(adj) and set(labels) == {0, 1}
        u, v = np.where(np.triu(adj, 1))
        cross = (labels[u] != labels[v]).mean()
        imbalance = abs(2 * labels.mean() - 1)
        assert np.isclose(cross, float(row["cut"]))
        assert np.isclose(imbalance, float(row["imbalance"]))
        assert imbalance <= 0.25 and int(row["violation"]) == 0
    expected = (7 + len(CFG["sensitivity"])) * len(CFG["seeds"]) * sum(
        len(arrays[s]) for s in ("test", "larger", "mixed"))
    assert len(original) == expected
    print(len(seen), "distinct graphs and", len(original), "valid evaluated partitions")
    if (OUT / "replay" / "episodes.csv").exists():
        replay = {k: r["partition"] for k, r in records(OUT / "replay")}
        assert original == replay
        print("All checkpoint and baseline decisions reproduced.")


if __name__ == "__main__":
    verify()
