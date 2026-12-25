"""Random starts against the corner start (same arenas and victims):  python search_rescue/report_random.py -> results/summary_random.json"""
import json

import numpy as np

from report import NAMES, RES, boot, table


def load(tag):
    two = [json.loads(x) for x in (RES / f"2d_test{tag}.jsonl").read_text().splitlines()]
    gz = [json.loads(p.read_text()) for p in sorted((RES / f"gazebo{tag}").glob("*/*.json"))]
    assert not [r for r in gz if "error" in r]
    return {"2d": two, "gazebo": gz}


def per_arena(rows, m):
    seeds = sorted({r["seed"] for r in rows if r["method"] == m})
    return seeds, np.array([np.mean([r["time"] for r in rows if r["method"] == m and r["seed"] == s]) for s in seeds])


if __name__ == "__main__":
    corner, rand, out = load(""), load("_random"), {}
    for k in ("2d", "gazebo"):
        out[k] = table(rand[k])
        out[k]["random_minus_corner_s"] = {}
        for m in NAMES:
            if m in out[k]["methods"]:
                (sa, a), (sb, b) = per_arena(rand[k], m), per_arena(corner[k], m)
                assert sa == sb
                out[k]["random_minus_corner_s"][m] = boot(a - b)
    (RES / "summary_random.json").write_text(json.dumps(out, indent=1))
    for k, t in out.items():
        print(k, t["arenas"], "arenas")
        for m, v in t["methods"].items():
            print(f"  {m:14s} {v['time_s']}  found {v['all_found']}/{v['missions']}  hit {v['collided_robots']}/{v['robots']}  random-corner {t['random_minus_corner_s'][m]}")
        print("  ", t["paired_time_difference_s"])
