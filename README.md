# Project 3 · Multi-objective graph partitioning using GNN and RL

**Author** Mustafa othman  - SeifEldin ibrahim

**Instructor** د. أحمد زكي بيومي  

**Course** Graph Neural Networks + Reinforcement Learning 

**Submission date** 20 December 2026

A GraphSAGE policy moves tasks between two machines. REINFORCE trains it to keep related tasks together while limiting the difference in load. The submitted checkpoints run on a CPU.

[Standalone notebook](notebook/GraphPartition.ipynb) · [Report](Report.docx) · [Presentation](Presentation.pptx) · [Experimental results](results/summary.csv)

## Explore the notebook

Open [the executed notebook](notebook/GraphPartition.ipynb) to follow graph generation, training and evaluation with Arabic explanations and English code. [Run it in Google Colab](https://colab.research.google.com/github/Mustafa-Othman/Graph-Partitioning-GNN-RL/blob/main/notebook/GraphPartition.ipynb) to reproduce the experiment from scratch on a CPU.

## Run the demo

From a fresh checkout or an extracted ZIP, install Python 3.12 with Tk, open PowerShell in this folder, and run the following.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

**Step** advances one move, **Play / pause** animates decisions and **Finish** jumps to the final partition. **Compare** scores the same graph with three classical methods. Switch between standard (`test`), larger and mixed graphs. The default graph is test index 0 with seed 11. Green is A, blue is B, and orange edges cross groups. The capacity rule applies to the final split. A STOP decision can leave the last two frames identical.

To print a trace without opening a window, use the following command. Graph indices run from 0 to 119 in every evaluation suite.

```powershell
.\.venv\Scripts\python.exe demo.py --text --suite test --index 0 --seed 11
```

## Reproduce the measured results

The quick path uses all 30 checkpoints and writes to `results/replay/`. The verifier recomputes the edge fractions and imbalances independently, checks the capacity bound and compares every replayed assignment with the original.

```powershell
.\.venv\Scripts\python.exe experiment.py --evaluate-only
.\.venv\Scripts\python.exe verify.py
```

For a complete run from generation through training, evaluation, plots and replay, use the commands below in a fresh copy. They regenerate the data, checkpoints, CSVs and figures. Timing varies by machine. The included report and slides describe the original run.

```powershell
.\.venv\Scripts\python.exe data.py
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe plots.py
.\.venv\Scripts\python.exe experiment.py --evaluate-only
.\.venv\Scripts\python.exe verify.py
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in place of the Windows interpreter. The desktop interface requires Tk. The experiment itself runs headlessly.

## Experiment

- [data.py](data.py) generates [graphs.npz](graphs.npz) locally. All graphs are synthetic and carry unit node and edge weights. No external download or third-party data license is required. The training labels use [NetworkX Kernighan–Lin bisection](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.kernighan_lin_bisection.html).
- [config.json](config.json) stores split specifications as [seed, graph count, nodes, within-block probability, across-block probability]. The implementation uses connected graphs with node counts divisible by eight. The supplied split seeds are independent. Each run uses 384 training graphs, 80 validation graphs and three suites of 120 held-out graphs each.
- [partition.py](partition.py) defines the dynamic state, legal moves, policy network and greedy rules. The state starts with a maximum-degree anchor in A. The terminal cost is the fraction of crossing edges plus 0.35 times the absolute group-size difference divided by node count. Final imbalance must be at most 25%. Reward equals negative terminal cost, with discount 1.
- [experiment.py](experiment.py) compares fixed and flexible greedy rules, Kernighan–Lin, MLP-RL, one-hop RL, supervised GNN imitation and two-layer GraphSAGE-RL. The weight study retrains the latter at 0 and 1 in addition to 0.35. Data schedules are paired across seeds 11, 22, 33, 44 and 55. Each learned setting uses width 32, Adam at 0.003, gradient clipping at 1, 100 updates, batch size 48 and validation every 20 updates. RL uses an entropy bonus of 0.01 and a leave-one-out baseline. Supervised training uses binary cross-entropy on training-only labels.
- [results/summary.csv](results/summary.csv) reports means and sample standard deviations across five seed means. The score column always uses 0.35. The weight column identifies the training objective. See [episodes.csv](results/episodes.csv) for every partition, [training.csv](results/training.csv) for time and model size, [validation.csv](results/validation.csv) for learning curves, and [environment.json](results/environment.json) for the recorded environment.
- [plots.py](plots.py) generates the [example](results/example.png), [cost comparison](results/main.png) and [learning curves](results/learning.png). [verify.py](verify.py) checks the data and output. Keep all files under results/models for a full replay.

The graph policy achieved 0.1789 mean cost on the standard test and 0.1727 on larger graphs. On the mixed suite, Kernighan–Lin achieved 0.3080 compared with 0.3386 for the graph policy. Lower cost is preferable. See the report for the cut and balance trade-off.

## Attribution

The implementation uses PyTorch for tensor operations and optimization, NetworkX for bisection, connectivity and layout, NumPy for generation, Matplotlib for plotting, and Tkinter for the demo. The mean aggregation and policy-gradient code were written for this project using the methods cited in the report. All checkpoints were trained locally from random initialization. No pretrained network or third-party dataset was used. OpenAI Codex assisted with design, implementation, running and verifying experiments, analysis, documentation and presentation preparation.
