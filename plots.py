"""Build figures from saved evaluation and validation logs."""
import csv
import os

from data import DATA, OUT, ROOT, CFG
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

BLUE = "#21568f"
GREEN = "#007864"
GOLD = "#c4601e"
INK = "#142d46"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK})


def read(file):
    with (OUT / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def example():
    adj = np.load(DATA)["test"][0]
    graph = nx.from_numpy_array(adj)
    first = next(r for r in read("episodes.csv") if r["method"] == "GraphSAGE-RL"
                 and r["suite"] == "test" and float(r["weight"]) == CFG["lambda"]
                 and int(r["seed"]) == 11 and int(r["graph"]) == 0)
    groups = np.array([int(x) for x in first["partition"]])
    pos = nx.spring_layout(graph, seed=7, iterations=130)
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    for cross in [False, True]:
        edges = [(a, b) for a, b in graph.edges if (groups[a] != groups[b]) == cross]
        nx.draw_networkx_edges(graph, pos, edgelist=edges, edge_color=GOLD if cross else "#bdcad5",
                               width=2.4 if cross else 1.2, ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_color=[GREEN if x else BLUE for x in groups],
                           node_size=610, edgecolors="white", ax=ax)
    nx.draw_networkx_labels(graph, pos, font_color="white", font_weight="bold", ax=ax)
    ax.axis("off")
    ax.margins(0.10)
    fig.savefig(OUT / "example.png", dpi=190)
    plt.close(fig)


def results():
    rows = [r for r in read("summary.csv") if float(r["weight"]) == CFG["lambda"]]
    main = sorted([r for r in rows if r["suite"] == "test"], key=lambda r: float(r["score"]))
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    bars = ax.barh([r["method"] for r in main], [float(r["score"]) for r in main],
                   color=[GREEN if r["method"] == "GraphSAGE-RL" else BLUE for r in main],
                   xerr=[float(r["score_sd"]) for r in main], capsize=3)
    ax.bar_label(bars, fmt="%.4f", padding=10)
    ax.set(xlim=(0, 0.285), xlabel="Mean cost (lower is better)")
    ax.invert_yaxis()
    fig.savefig(OUT / "main.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    curves = read("validation.csv")
    for name, color in zip(["MLP-RL", "One-hop RL", "GraphSAGE-RL", "GNN imitation"],
                           [GOLD, BLUE, GREEN, "#76609c"]):
        subset = [r for r in curves if r["method"] == name and float(r["weight"]) == CFG["lambda"]]
        steps = sorted({int(r["update"]) for r in subset})
        values = [[float(r["score"]) for r in subset if int(r["update"]) == step] for step in steps]
        ax.errorbar(steps, np.mean(values, 1), yerr=np.std(values, 1, ddof=1), marker="o",
                    label=name, capsize=3, color=color)
    ax.set(xticks=steps, xlabel="Optimizer update", ylabel="Validation cost")
    ax.legend(ncol=2, frameon=False)
    fig.savefig(OUT / "learning.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    example()
    results()
