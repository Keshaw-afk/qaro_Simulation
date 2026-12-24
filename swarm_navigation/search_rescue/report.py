"""Tables and graphs from the raw results:  python search_rescue/report.py  (needs matplotlib) -> results/summary.json, figures/*.png"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
NAMES = ("nearest", "nearest_coord", "greedy", "random", "rsa", "hba", "ssa")
LABEL = {"nearest": "Nearest spot", "nearest_coord": "Nearest, taking turns", "greedy": "Greedy team score", "random": "Random search",
         "rsa": "RSA (reptile)", "hba": "HBA (honey badger)", "ssa": "SSA (squirrel)"}
ALG, RULE, INK, SOFT = "#2a78d6", "#a3a29b", "#22211f", "#6b6a64"
T_MAX = 240.0


def boot(d, n=10000):
    """mean and 95% bootstrap interval over arenas"""
    d = np.asarray(d, float)
    m = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(x), 2) for x in (d.mean(), *np.percentile(m, [2.5, 97.5]))]


def table(rows):
    seeds = sorted({r["seed"] for r in rows})
    out, per = {}, {}
    for m in NAMES:
        by = [[r for r in rows if r["method"] == m and r["seed"] == s] for s in seeds]
        if not all(by):
            continue
        flat = [r for b in by for r in b]
        per[m] = np.array([np.mean([r["time"] for r in b]) for b in by])
        out[m] = {"missions": len(flat), "time_s": boot(per[m]), "all_found": sum(r["all_found"] for r in flat),
                  "per_victim_s": round(float(np.mean([[T_MAX if f is None else f for f in r["found_t"]] for r in flat])), 1),
                  "searched_20s": round(float(np.mean([r["cover_5s"][min(4, len(r["cover_5s"]) - 1)] for r in flat])), 3),
                  "collided_robots": sum(c is not None for r in flat for c in r["cause"]), "robots": 4 * len(flat)}
        if "travel_m" in flat[0]:
            out[m]["travel_m"] = round(float(np.mean([r["travel_m"] for r in flat])), 1)
            out[m]["choose_ms"] = round(float(np.median([r["choose_ms"] for r in flat])), 1)
    diff = {f"{a} - {b}": boot(per[a] - per[b]) for a in ("rsa", "hba", "ssa") for b in ("nearest_coord", "greedy", "random") if a in per and b in per}
    diff.update({f"{a} - {b}": boot(per[a] - per[b]) for a, b in (("greedy", "nearest_coord"), ("nearest_coord", "nearest")) if a in per and b in per})
    return {"arenas": len(seeds), "methods": out, "paired_time_difference_s": diff}


def bars(ax, vals, title, fmt="{:.1f}", xlabel=""):
    y = np.arange(len(vals))[::-1]
    for i, (m, v) in zip(y, vals.items()):
        lo, hi = (v[1], v[2]) if len(v) == 3 else (None, None)
        ax.barh(i, v[0], 0.62, color=ALG if m in ("rsa", "hba", "ssa") else RULE)
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=INK, lw=1.4)
        ax.text((hi if lo is not None else v[0]) + 0.012 * ax.get_xlim()[1], i, fmt.format(v[0]), va="center", color=INK, fontsize=9.5)
    ax.set_yticks(y, [LABEL[m] for m in vals], color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=SOFT)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=SOFT); ax.tick_params(axis="y", labelcolor=INK)


def key(fig):
    h = [plt.Rectangle((0, 0), 1, 1, color=ALG), plt.Rectangle((0, 0), 1, 1, color=RULE)]
    fig.legend(h, ["algorithms from the assignment", "simple methods"], loc="lower center", ncol=2, frameon=False, fontsize=9)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    s = {"2d": table([json.loads(x) for x in (RES / "2d_test.jsonl").read_text().splitlines()])}
    gz = [json.loads(p.read_text()) for p in sorted((RES / "gazebo").glob("*/*.json"))]
    if gz:
        s["gazebo"] = table([r for r in gz if "error" not in r])
        s["gazebo"]["retried"] = [f"{r['method']} {r['seed']} attempt {r['attempt']}" for r in gz if r["attempt"] > 1]
        s["gazebo"]["failed"] = [f"{r['method']} {r['seed']}" for r in gz if "error" in r]
    dec = json.loads((RES / "decisions.json").read_text())
    s["decision_quality"] = {m: round(float(np.mean([r[m] / r["best"] for r in dec])), 3) for m in NAMES}
    for name, files in (("slam2d", sorted(RES.glob("slam2d_*.json"))),):
        s[name] = {f.stem.split("_")[1]: {k: round(float(np.mean([r[k] for r in json.loads(f.read_text())])), 2)
                                         for k in ("time", "all_found", "err_mean_cm", "err_final_cm", "yaw_mean_deg")}
                   | {"worst_cm": max(r["err_max_cm"] for r in json.loads(f.read_text())), "n": len(json.loads(f.read_text())),
                      "collided_robots": sum(c is not None for r in json.loads(f.read_text()) for c in r["cause"])} for f in files}
    sg = [json.loads(p.read_text()) for p in sorted((RES / "gazebo_slam").glob("*/*.json"))]
    if sg:
        ok = [r for r in sg if "error" not in r]
        s["slam_gazebo"] = {"missions": len(ok), "all_found": sum(r["all_found"] for r in ok), "time_s": round(float(np.mean([r["time"] for r in ok])), 1),
                            "err_mean_cm": round(float(np.mean([r["pose_err_mean_cm"] for r in ok])), 2), "err_max_cm": max(r["pose_err_max_cm"] for r in ok),
                            "collided_robots": sum(c is not None for r in ok for c in r["cause"]), "failed": len(sg) - len(ok)}
    (RES / "summary.json").write_text(json.dumps(s, indent=1))

    sets = [("2d", "2D simulator")] + ([("gazebo", "3D Gazebo")] if gz else [])
    fig, axs = plt.subplots(1, len(sets), figsize=(5.6 * len(sets), 4.1), squeeze=False, sharey=True)
    for ax, (k, t) in zip(axs[0], sets):
        ax.set_xlim(0, 1.15 * max(v["time_s"][2] for v in s[k]["methods"].values()))
        bars(ax, {m: v["time_s"] for m, v in s[k]["methods"].items()}, f"{t}, {s[k]['arenas']} unseen arenas", xlabel="seconds until all 6 victims are found (lower is better)")
    key(fig); fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "mission_time.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.set_xlim(0, 112)
    bars(ax, {m: [100 * v] for m, v in s["decision_quality"].items()}, f"Quality of the team plan on {len(dec)} identical decisions", "{:.0f}%", "score, % of the best known plan (higher is better)")
    key(fig); fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "decision_quality.png", dpi=160); plt.close(fig)
    print(json.dumps(s, indent=1))
