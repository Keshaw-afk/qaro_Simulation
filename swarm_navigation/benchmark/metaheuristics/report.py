"""Statistics and graphs for RESULTS.md from the saved results (needs matplotlib, which is not in requirements.txt).
    python benchmark/metaheuristics/report.py      # -> results/summary.json, figures/*.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import search as S
from fast_eval import C

FIG = S.HERE / "figures"
FIG.mkdir(exist_ok=True)
NAMES = {"hba": "Honey Badger", "ssa": "Squirrel", "rsa": "Reptile", "random": "Random search"}
COLOR = {"hba": "#257de0", "ssa": "#f47230", "rsa": "#00b894", "random": "#8a8a8a"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 13, "axes.titlelocation": "left", "figure.dpi": 160, "axes.axisbelow": True})

runs = json.loads((S.OUT / "runs.json").read_text())
val = json.loads((S.OUT / "validation.json").read_text())["summary"]["val_shield1"]
test = json.loads((S.OUT / "test.json").read_text())
ppo = C.summarize(json.loads((C.OUT / "raw" / "ppo__test__shield1.json").read_text()))
cached = S.cache()
author = {k: S.AUTHOR[k] for k in S.BOUNDS}
if S.key(author) not in cached:  # reference line only: scored after the search, never shown to any method
    S.log(author, S.evaluate(author), method="author", seed=-1)
author_fit = S.cache()[S.key(author)]

# ---- graph 1: convergence
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.axhline(author_fit, color=MUTED, lw=1.5, ls=(0, (6, 4)))
ax.text(73, author_fit - 0.004, f"Author's settings {author_fit:.3f}", ha="right", color=MUTED, va="top", fontsize=10)
ends = {}
for m in ("random", "rsa", "ssa", "hba"):
    tr = [np.maximum.accumulate([t["fitness"] for t in r["trace"]]) for r in runs if r["method"] == m]
    y = np.mean(tr, 0)
    ax.plot(np.arange(1, len(y) + 1), y, color=COLOR[m], lw=2, solid_capstyle="round", label=NAMES[m])
    ends[m] = float(y[-1])
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, -0.01), ncol=2)
ax.set(xlabel="Settings tried", ylabel="Best score so far (mean of 5 runs)", xlim=(0, 74))
ax.set_title("Honey Badger and Squirrel find good settings fastest")
ax.grid(axis="y", color=GRID, lw=1)
fig.tight_layout(); fig.savefig(FIG / "convergence.png"); plt.close(fig)

# ---- graph 2: held-out test, every run
fig, ax = plt.subplots(figsize=(8, 4.2))
T = test["summary"]["test_shield1"]
win = {m: max(range(5), key=lambda s: C.score(val[f"{m}_s{s}"])) for m in NAMES}
for i, m in enumerate(NAMES):
    x = [T[f"{m}_s{s}"]["success"] * 100 for s in range(5)]
    for s, v in enumerate(x):
        dup = sum(abs(v - u) < 1e-9 for u in x[:s])
        ax.scatter(v, i + 0.17 * dup, s=130 if s == win[m] else 70, color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=4 if s == win[m] else 3)
    ax.text(97.3, i, f"{x[win[m]]:.1f}%", va="center", fontweight="bold")
for v, t, ha, dx in ((T["author"]["success"] * 100, "Author's settings", "left", 0.15), (ppo["success"] * 100, "PPO neural network", "left", 0.15)):
    ax.axvline(v, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(v + dx, -0.62, f"{t} {v:.1f}%", color=MUTED, fontsize=10, ha=ha)
ax.set_yticks(range(4), [NAMES[m] for m in NAMES], color=INK); ax.set_ylim(3.5, -0.9); ax.set_xlim(82.5, 99)
ax.set_xticks(range(84, 97, 2), [f"{v}%" for v in range(84, 97, 2)])
ax.grid(axis="x", color=GRID, lw=1); ax.tick_params(length=0)
ax.set_xlabel("Robots reaching their goal in 100 unseen arenas\n(large dot and number: the run picked on validation)")
ax.set_title("Every RSA, HBA and SSA run beats the author's settings")
fig.tight_layout(); fig.savefig(FIG / "test_success.png"); plt.close(fig)

# ---- Gazebo
gz = {}
for n in ("rsa_s3", "author"):
    rs = [json.loads((S.OUT / "gazebo" / n / f"{k}.json").read_text()) for k in range(100, 120)]
    gz[n] = {"status": [r["status"] for r in rs], "time": [t for r in rs for s, t in zip(r["status"], r["time"]) if s == "success"]}
o = {n: np.array(g["status"]) for n, g in gz.items()}
idx = np.random.default_rng(0).integers(0, 20, (10000, 20))
d = (o["rsa_s3"] == "success").mean(1) - (o["author"] == "success").mean(1)
G = {n: {**{s: int((a == s).sum()) for s in ("success", "collision", "timeout", "error")}, "all_four": int((a == "success").all(1).sum()),
         "success_ci": np.percentile((a == "success").mean(1)[idx].mean(1), [2.5, 97.5]).tolist(), "time_s": float(np.mean(gz[n]["time"]))} for n, a in o.items()}
G["difference"] = {"success": float(d.mean()), "ci": np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist()}
fig, ax = plt.subplots(figsize=(8, 2.9))
OC = (("success", "Reached goal", "#257de0"), ("timeout", "Ran out of time", "#f47230"), ("collision", "Collided", "#00b894"))
for i, n in enumerate(("rsa_s3", "author")):
    left = 0
    for k, lab, c in OC:
        w = G[n][k]
        ax.barh(i, w, left=left, height=0.42, color=c, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
        if w:
            ax.text(left + w / 2 if w > 1 else 80.8, i, str(w), ha="center" if w > 1 else "left", va="center", color="white" if k == "success" else INK, fontweight="bold")
        left += w
ax.set_yticks([0, 1], ["Tuned (Reptile)", "Author's settings"], color=INK); ax.set_ylim(1.5, -0.5); ax.set_xlim(0, 80)
ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("Robots, out of 80 (20 unseen arenas)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
ax.set_title("In Gazebo, the tuned controller gets far more robots home")
fig.tight_layout(); fig.savefig(FIG / "gazebo.png"); plt.close(fig)

out = {"author_fitness_on_tuning_layouts": author_fit, "mean_final_fitness": ends, "validation_winner": win, "gazebo": G}
(S.OUT / "summary.json").write_text(json.dumps(out, indent=1), newline="\n")
print(json.dumps(out, indent=1))
