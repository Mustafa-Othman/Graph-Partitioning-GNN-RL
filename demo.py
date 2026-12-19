"""Step through a trained policy on any held-out graph, or print the trace."""
import argparse
import tkinter as tk
from tkinter import ttk

import networkx as nx
import numpy as np
import torch

from data import CFG, DATA
from experiment import SPLITS, WEIGHT, checkpoint, solve
from partition import Policy, metrics, rollout

NAME = "GraphSAGE-RL"
COLORS = ("#245698", "#087963")


def load(seed):
    model = Policy(CFG["hidden"])
    model.load_state_dict(torch.load(checkpoint(NAME, seed, WEIGHT), map_location="cpu", weights_only=True))
    return model.eval()


def describe(adj, side):
    cut, gap, _ = metrics(adj, side)
    a = int(side.sum())
    edges = int(adj.sum() / 2)
    count = round(cut.item() * edges)
    return (f"A = {a}    B = {adj.size(1)-a}      Crossings = {count}/{edges} "
            f"({cut.item():.1%})      Imbalance = {gap.item():.1%}      Cost = {(cut + WEIGHT*gap).item():.3f}")


@torch.no_grad()
def run(suite, index, seed):
    with np.load(DATA) as data:
        adj = torch.from_numpy(data[suite][index:index+1])
    trace = []
    model = load(seed)
    rollout(adj, model, trace=trace)
    return adj, trace


class Demo:
    def __init__(self, root, args):
        self.root = root
        self.seed = args.seed
        root.title("Graph partitioning   /   GraphSAGE + REINFORCE")
        bar = ttk.Frame(root, padding=12)
        bar.pack(fill="x")
        self.suite = tk.StringVar(value=args.suite)
        self.index = args.index
        box = ttk.Combobox(bar, values=SPLITS, textvariable=self.suite, state="readonly", width=9)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _: self.open(0))
        for label, fn in [("Next graph", lambda: self.open(self.index + 1)), ("Restart", self.restart),
                          ("Step", self.step), ("Play / pause", self.play), ("Finish", self.finish),
                          ("Compare", self.compare)]:
            ttk.Button(bar, text=label, command=fn).pack(side="left", padx=4)
        self.title = ttk.Label(root, font=("Segoe UI", 13, "bold"))
        self.title.pack(pady=4)
        self.canvas = tk.Canvas(root, width=810, height=393, bg="#fcfcfa", highlightthickness=0)
        self.canvas.pack(fill="x")
        self.metrics = ttk.Label(root, font=("Segoe UI", 11))
        self.metrics.pack(pady=6)
        ttk.Label(root, text="Green = A     Blue = B     Orange = crossing edge     Ring = latest move").pack(pady=6)
        self.timer = None
        self.open(args.index)

    def open(self, index):
        self.index = index % CFG["splits"][self.suite.get()][1]
        self.adj, self.trace = run(self.suite.get(), self.index, self.seed)
        self.graph = nx.from_numpy_array(self.adj[0].numpy())
        coords = np.array(list(nx.spring_layout(self.graph, seed=7, iterations=130).values()))
        self.xy = 25 + (coords - coords.min(0)) / np.ptp(coords, axis=0) * [760, 343]
        self.restart()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def restart(self):
        self.pause()
        self.pos = 0
        self.draw()

    def finish(self):
        self.pause()
        self.pos = len(self.trace) - 1
        self.draw()

    def step(self):
        self.pause()
        self.pos = min(self.pos + 1, len(self.trace)-1)
        self.draw()

    def play(self):
        if self.timer is not None:
            self.pause()
            return
        if self.pos == len(self.trace) - 1:
            self.restart()
        self.tick()

    def tick(self):
        self.timer = None
        self.step()
        if self.pos < len(self.trace)-1:
            self.timer = self.root.after(950, self.tick)

    def draw(self):
        c = self.canvas
        c.delete("all")
        side = self.trace[self.pos][0].numpy().astype(int)
        prev = self.trace[self.pos - 1][0].numpy() if self.pos else np.zeros_like(side)
        changed = np.flatnonzero(side != prev)
        move = f"Move node {changed[0]} to A" if changed.size else "STOP"
        if self.pos == 0:
            move = f"Anchor node {changed[0]} in A"
        if self.pos == len(self.trace)-1:
            move += "  /  Final partition"
        self.title.configure(text=f"{self.suite.get()} graph {self.index}    ·    Step {self.pos}    ·    {move}")
        for u, v in self.graph.edges:
            cross = side[u] != side[v]
            c.create_line(*self.xy[u], *self.xy[v], fill="#df772e" if cross else "#c6ced8",
                          width=2 if cross else 1)
        for i, (x, y) in enumerate(self.xy):
            if i in changed:
                c.create_oval(x-19, y-19, x+19, y+19, outline="#222c3d", width=2)
            c.create_oval(x-15, y-15, x+15, y+15, fill=COLORS[side[i]], outline="white")
            c.create_text(x, y, text=str(i), fill="white", font=("Segoe UI", 10, "bold"))
        self.metrics.configure(text=describe(self.adj, self.trace[self.pos]))

    @torch.no_grad()
    def compare(self):
        self.pause()
        view = tk.Toplevel(self.root)
        view.title("Final results on this graph")
        ttk.Label(view, text=f"{self.suite.get()} graph {self.index}   /   Seed {self.seed}   /   Lower cost wins",
                  font=("Segoe UI", 12, "bold")).grid(row=0, columnspan=2, pady=12)
        for i, name in enumerate([NAME, "Flexible greedy", "Greedy", "Kernighan-Lin"], 1):
            side = self.trace[-1] if name == NAME else solve(name, None, self.seed, WEIGHT, self.adj)
            ttk.Label(view, text=name).grid(row=i, column=0, sticky="w", padx=12, pady=9)
            ttk.Label(view, text=describe(self.adj, side)).grid(row=i, column=1, padx=12, sticky="w")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SPLITS, default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, choices=CFG["seeds"], default=11)
    parser.add_argument("--text", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.index < CFG["splits"][args.suite][1]:
        parser.error("Graph index is outside this split")
    if args.text:
        adj, trace = run(args.suite, args.index, args.seed)
        for i, side in enumerate(trace):
            print(i, describe(adj, side), "A:", torch.where(side[0] == 1)[0].tolist())
    else:
        root = tk.Tk()
        Demo(root, args)
        root.mainloop()
