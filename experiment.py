"""Train, select on validation, and report every seed on three held-out suites."""
import argparse
import csv
import json
import platform
import sys
from time import perf_counter

import networkx as nx
import numpy as np
import torch
from torch.nn import functional as F

from data import CFG, DATA, OUT, classic, prepare
from partition import Policy, State, flexible_greedy, greedy, metrics, rollout, supervised_split

WEIGHT = CFG["lambda"]
METHODS = {"MLP-RL": 0, "One-hop RL": 1, "GraphSAGE-RL": 2, "GNN imitation": 2}
SPLITS = ("test", "larger", "mixed")


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predict(model, name, adj):
    if name == "GNN imitation":
        return supervised_split(adj, model)
    return rollout(adj, model)[0]


def train(name, seed, weight, arrays, history):
    torch.manual_seed(seed)
    schedule = torch.Generator().manual_seed(seed)
    imitation = name == "GNN imitation"
    model = Policy(CFG["hidden"], METHODS[name], imitation)
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    best = float("inf")
    train_graphs = arrays["train"]
    for step in range(1, CFG["updates"] + 1):
        idx = torch.randint(len(train_graphs), (CFG["batch"],), generator=schedule)
        adj = train_graphs[idx]
        if imitation:
            logits = model.classify(State(adj))
            loss = F.binary_cross_entropy_with_logits(logits, arrays["labels"][idx])
        else:
            side, log_prob, entropy = rollout(adj, model, sample=True)
            cut, imbalance, _ = metrics(adj, side)
            # Terminal REINFORCE return, gamma = 1. The other episodes form the baseline.
            reward = -(cut + weight * imbalance)
            baseline = (reward.sum() - reward) / (len(reward) - 1)
            loss = -((reward - baseline) * log_prob + CFG["entropy"] * entropy).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % CFG["validate_every"] == 0:
            with torch.no_grad():
                val = arrays["validation"]
                cut, imbalance, _ = metrics(val, predict(model, name, val))
                objective = (cut + weight * imbalance).mean().item()
            history.append(dict(method=name, seed=seed, weight=weight, update=step,
                                cut=cut.mean().item(), imbalance=imbalance.mean().item(), score=objective))
            if objective < best:
                best = objective
                selected = {key: value.detach().clone() for key, value in model.state_dict().items()}
                best_step = step
    model.load_state_dict(selected)
    return model.eval(), best_step


def checkpoint(name, seed, weight):
    return OUT / "models" / f"{name.replace(' ', '_')}_{seed}_{weight:g}.pt"


def solve(name, model, seed, weight, adj):
    if name == "Kernighan-Lin":
        return torch.from_numpy(np.stack([classic(a.numpy(), seed * 10000 + i)
                                          for i, a in enumerate(adj)]))
    if name == "Greedy":
        return rollout(adj, greedy)[0]
    if name == "Flexible greedy":
        return flexible_greedy(adj, weight)
    return predict(model, name, adj)


@torch.no_grad()
def evaluate(name, model, seed, weight, arrays, records):
    for split in SPLITS:
        adj = arrays[split]
        solve(name, model, seed, weight, adj[:4])
        times = []
        for _ in range(3):
            start = perf_counter()
            side = solve(name, model, seed, weight, adj)
            times.append(perf_counter() - start)
        milliseconds = float(np.median(times)) * 1000 / len(adj)
        cut, imbalance, invalid = metrics(adj, side)
        if invalid.any():
            raise RuntimeError("Capacity constraint violated")
        for i in range(len(adj)):
            records.append(dict(method=name, seed=seed, weight=weight, suite=split, graph=i,
                                cut=cut[i].item(), imbalance=imbalance[i].item(),
                                violation=int(invalid[i]), ms=milliseconds,
                                partition="".join(str(int(x)) for x in side[i])))


def summarize(records):
    groups = {}
    for r in records:
        key = r["method"], r["weight"], r["suite"]
        groups.setdefault(key, {}).setdefault(r["seed"], []).append(r)
    rows = []
    for (name, weight, suite), seeds in groups.items():
        row = dict(method=name, weight=weight, suite=suite, seeds=len(seeds))
        for metric in ["cut", "imbalance", "violation", "ms", "score"]:
            values = [np.mean([r["cut"] + WEIGHT*r["imbalance"] if metric == "score" else r[metric]
                               for r in runs]) for runs in seeds.values()]
            row[metric] = float(np.mean(values))
            row[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true", help="Replay saved models without retraining")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not DATA.exists():
        prepare()
    arrays = {name: torch.from_numpy(x) for name, x in np.load(DATA).items()}
    target = OUT / "replay" if args.evaluate_only else OUT
    target.mkdir(exist_ok=True, parents=True)
    (OUT / "models").mkdir(exist_ok=True, parents=True)
    records, history, timings = [], [], []
    settings = [(name, WEIGHT) for name in METHODS]
    settings += [("GraphSAGE-RL", w) for w in CFG["sensitivity"]]
    for seed in CFG["seeds"]:
        for name in ("Greedy", "Flexible greedy", "Kernighan-Lin"):
            evaluate(name, None, seed, WEIGHT, arrays, records)
        for name, weight in settings:
            path = checkpoint(name, seed, weight)
            if args.evaluate_only:
                model = Policy(CFG["hidden"], METHODS[name], name == "GNN imitation")
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                model.eval()
            else:
                start = perf_counter()
                model, step = train(name, seed, weight, arrays, history)
                elapsed = perf_counter() - start
                timings.append(dict(method=name, seed=seed, weight=weight, selected_step=step,
                                    seconds=elapsed, parameters=sum(p.numel() for p in model.parameters())))
                torch.save(model.state_dict(), path)
                print(f"{seed} {name} weight {weight:g} in {elapsed:.1f}s, update {step}", flush=True)
            evaluate(name, model, seed, weight, arrays, records)
    save_csv(target / "episodes.csv", records)
    save_csv(target / "summary.csv", summarize(records))
    if not args.evaluate_only:
        save_csv(target / "validation.csv", history)
        save_csv(target / "training.csv", timings)
        versions = dict(os=platform.platform(), cpu=platform.processor(), python=sys.version,
                        torch=torch.__version__, numpy=np.__version__, networkx=nx.__version__,
                        threads=torch.get_num_threads(), config=CFG)
        (OUT / "environment.json").write_text(json.dumps(versions, indent=2))


if __name__ == "__main__":
    main()
