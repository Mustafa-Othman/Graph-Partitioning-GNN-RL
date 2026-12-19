"""A batched two-way partition environment and node-scoring policies."""
import torch
from torch import nn
from torch.distributions import Categorical


def metrics(adj, side):
    n = adj.size(1)
    load = side.sum(1)
    crossing = ((adj @ side.unsqueeze(-1)).squeeze(-1) * (1 - side)).sum(1)
    cut = crossing / (adj.sum((1, 2)) / 2)
    imbalance = (2 * load / n - 1).abs()
    return cut, imbalance, imbalance > 0.25


class State:
    """Start with one anchor in A. Every other node stays in B until moved."""
    def __init__(self, adj):
        self.adj = adj
        self.n = adj.size(1)
        self.degree = adj.sum(2)
        self.mean = adj / self.degree.unsqueeze(-1)
        self.anchor = torch.zeros_like(self.degree).scatter_(1, self.degree.argmax(1, keepdim=True), 1)
        self.side = self.anchor.clone()
        self.done = torch.zeros(len(adj), dtype=torch.bool)

    def features(self):
        fraction = (self.mean @ self.side.unsqueeze(2)).squeeze(2)
        load = self.side.mean(1, keepdim=True).expand_as(self.side)
        return torch.stack((self.degree / (self.n - 1), self.anchor, self.side, fraction, load), 2)

    def mask(self, scores, stop):
        scores = scores.masked_fill(self.side.bool() | self.done[:, None], -torch.inf)
        stop = stop.masked_fill(self.side.sum(1) < 3 * self.n // 8, -torch.inf)
        return torch.cat((scores, stop[:, None]), 1)

    def move(self, action):
        # The final column is STOP. Finished rows stay frozen while other graphs continue.
        self.side = self.side + (torch.arange(self.n)[None, :] == action[:, None]).float()
        self.done |= (action == self.n) | (self.side.sum(1) >= 5 * self.n // 8)


class Policy(nn.Module):
    def __init__(self, width, hops=2, supervised=False):
        super().__init__()
        self.hops = hops
        self.layers = nn.ModuleList([
            nn.Linear(size * (2 if layer < hops else 1), width)
            for layer, size in enumerate((5, width))
        ])
        self.score = nn.Linear(width, 1)
        if not supervised:
            self.stop = nn.Linear(width, 1)

    def encode(self, state):
        h = state.features()
        for i, layer in enumerate(self.layers):
            if i < self.hops:
                h = torch.cat([h, state.mean @ h], dim=2)
            h = torch.tanh(layer(h))
        return h

    def forward(self, state):
        h = self.encode(state)
        return state.mask(self.score(h).squeeze(-1), self.stop(h.mean(1)).squeeze(-1))

    def classify(self, state):
        return self.score(self.encode(state)).squeeze(-1)


def rollout(adj, policy, sample=False, trace=None):
    state = State(adj)
    log_prob = torch.zeros(len(adj))
    entropy = torch.zeros(len(adj))
    if trace is not None:
        trace.append(state.side.clone())
    for _ in range(5 * state.n // 8 - 1):
        if state.done.all():
            break
        logits = policy(state)
        if sample:
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = log_prob + dist.log_prob(action)
            entropy = entropy + dist.entropy()
        else:
            action = logits.argmax(1)
        state.move(action)
        if trace is not None:
            trace.append(state.side.clone())
    return state.side, log_prob, entropy


def greedy(state):
    # Moving v adds deg(v) - 2 * neighbors_in_A crossing edges.
    neighbors = (state.adj @ state.side.unsqueeze(2)).squeeze(2)
    scores = 2 * neighbors - state.degree
    # Greedy is an exact bisection, stopping at half the nodes.
    stop = torch.where(state.side.sum(1) >= state.n // 2, torch.inf, -torch.inf)
    return state.mask(scores, stop)


def flexible_greedy(adj, weight):
    """Return the best feasible prefix of the greedy growth order."""
    state = State(adj)
    best = torch.full((len(adj),), torch.inf)
    result = state.side.clone()
    for size in range(2, 5 * state.n // 8 + 1):
        scores = greedy(state)[:, :-1]
        state.move(scores.argmax(1))
        if size >= 3 * state.n // 8:
            cut, imbalance, _ = metrics(adj, state.side)
            cost = cut + weight * imbalance
            result = torch.where((cost < best)[:, None], state.side, result)
            best = torch.minimum(best, cost)
    return result


def supervised_split(adj, model):
    state = State(adj)
    logits = model.classify(state).masked_fill(state.anchor.bool(), torch.inf)
    return torch.zeros_like(logits).scatter_(1, logits.topk(state.n // 2, dim=1).indices, 1)
