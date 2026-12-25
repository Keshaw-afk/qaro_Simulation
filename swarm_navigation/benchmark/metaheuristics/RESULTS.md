# Results: tuning the rule controller with RSA, HBA and SSA

2026-12-24. Plan fixed before any result: `PROTOCOL.md`. Numbers: `results/*.json`, graphs: `report.py`.

## Short answer
- **All three algorithms found clearly better settings than the author's 50-set grid search.** On 100 unseen arenas (2D, 400
  robots) success rises from 84.0% to 93.0-95.0%, and all 15 runs beat the author's settings (every 95% interval above zero).
- **It carries over to Gazebo:** 76 of 80 robots reach their goal with the tuned settings, 63 of 80 with the author's
  (+16.2 points, 95% interval +6.2 to +27.5).
- **No clear winner among the three.** HBA and SSA are more consistent and much faster to improve; RSA varies more.
- **Part of the gain comes from the wider search range,** not the algorithms: random search with the same budget also beats the
  author's settings in its best run (91.0%). Only HBA's chosen run is clearly better than random search's chosen run.
- **The price is time:** successful robots need 11.6-13.0 s instead of 9.6 s (2D), 11.9 s instead of 9.1 s (Gazebo).

## Held-out test, 2D, layouts 100-199 (400 robots per row), safety layer on
One run per method, chosen on validation layouts. Differences: paired bootstrap over layouts, 95% interval.

| Settings from | Success | Collision | Timeout | Time to goal | Success vs author | Success vs random search |
|---|---|---|---|---|---|---|
| HBA (seed 1) | **95.0%** | 0.5% | 4.5% | 11.6 s | +11.0 [+7.2, +14.8] | +4.0 [+1.8, +6.2] |
| RSA (seed 3) | 93.5% | 0.8% | 5.8% | 12.3 s | +9.5 [+6.0, +13.2] | +2.5 [0.0, +5.0] |
| SSA (seed 3) | 93.0% | 0.8% | 6.2% | 13.0 s | +9.0 [+5.2, +13.0] | +2.0 [-0.5, +4.5] |
| Random search (seed 2) | 91.0% | 0.5% | 8.5% | 11.4 s | +7.0 [+3.7, +10.8] | - |
| Author's settings | 84.0% | 2.5% | 13.5% | 9.6 s | - | - |
| PPO neural network (published result) | 90.2% | 4.5% | 5.2% | 10.9 s | | |

Against PPO only HBA's success is clearly higher (+4.8 [+2.0, +7.8]); collisions are lower for all three.
The author's row reproduces the published 84.0 / 2.5 / 13.5 exactly.

![Test success of every run](figures/test_success.png)

| Mean of 5 runs | Success, safety layer on (range) | Success, safety layer off |
|---|---|---|
| HBA | 93.1% (90.5-95.5) | 93.9% |
| SSA | 92.7% (90.0-95.0) | 94.1% |
| RSA | 91.9% (87.5-95.0) | 93.7% |
| Random search | 88.1% (83.8-91.0) | 88.4% |
| Author's settings | 84.0% | 84.5% |

With the safety layer off, PPO falls to 68.0%; the tuned rule controllers do not need it.

## How the search went
![Convergence](figures/convergence.png)

Best score on the 50 tuning layouts, mean of 5 runs: HBA 0.929, SSA 0.927, RSA 0.888, random 0.859 (author's settings, scored
afterwards for reference: 0.770). HBA and SSA had most of their gain after about 25 tries. RSA gained nothing until its
last quarter (the "hunting cooperation" phase, which searches around the best solution), then improved in 4 of 5 runs.

## Settings found
| | horizon (s) | margin (m) | w_clear | w_head | w_speed |
|---|---|---|---|---|---|
| Author | 0.7 | 0.020 | 2.0 | 0.1 | 0.2 |
| HBA seed 1 | 1.46 | 0.044 | 1.25 | 0 | 0.99 |
| RSA seed 3 | 2.00 | 0.027 | 1.56 | 0 | 0.53 |
| SSA seed 3 | 1.60 | 0.050 | 4.26 | 0 | 0.92 |

Common points of the three: look further ahead, reward speed more, do not reward facing the goal. The author's grid never
varied w_speed. Most of the gain is fewer timeouts, i.e. fewer robots that get stuck.

## Gazebo, layouts 100-119 (80 robots), safety layer on
| Settings | Reached goal | Collided | Timed out | Arenas with all four | Time to goal |
|---|---|---|---|---|---|
| **RSA seed 3** (winner on validation) | **76** (95.0%) | 1 | 3 | 16 of 20 | 11.9 s |
| Author's | 63 (78.8%) | 3 | 14 | 9 of 20 | 9.1 s |

![Gazebo outcomes](figures/gazebo.png)

RSA's run was sent to Gazebo because the plan said "best validation score" (0.949, against 0.946 SSA and 0.945 HBA). HBA then did
best on the test, but switching after seeing the test would be picking the winner with hindsight. HBA and SSA were not run
in Gazebo. The author's published Gazebo result was 64 of 80, on another machine.

## Limits
- Gazebo: 20 arenas, one run each, so the interval is wide.
- Several solutions sit on the edge of the search range (horizon 2.0, w_head 0, w_speed 1.0); a wider range might do better.
- Small budget (72 tries, population 8). Rankings could change with more. None of the algorithms' own parameters were tuned.
- RSA is drawn toward zero by its equations. Here w_head = 0 happens to be good, which may help it.
- RSA was written from its paper; HBA and SSA from the mealpy library, because those papers were not available. Choices where a
  source was unclear are listed in `optimizers.py`.

## Notes on the runs
- Four Gazebo start-up failures (no robot had moved), each run again: layouts 105 and 119 (clock did not start; automatic
  retry), 108 with RSA's settings (no odometry yet) and 119 with the author's (first camera frame incomplete). The last two
  stopped the script; it now retries them too, and they and layout 109 (RSA) were started by hand.
- Layouts 108 and 109 with the author's settings were run twice by mistake; both runs had the same outcomes.
- The search used `fast_eval.py` (about 4x faster, outcomes identical to the benchmark's evaluator on 700 robots).
  Validation and test used the benchmark's own unmodified evaluator.

## Reproduce (from `swarm_navigation/`, Windows: `.venv\Scripts\python`)
```
.venv/bin/python tests/test_metaheuristics.py
.venv/bin/python benchmark/metaheuristics/search.py search 8      # about 1 h 45 min on 8 cores; move results/ away for a fresh run
.venv/bin/python benchmark/metaheuristics/search.py validate 8    # 12 min
.venv/bin/python benchmark/metaheuristics/search.py test 8        # 25 min
.venv/bin/python benchmark/metaheuristics/report.py               # only to redraw the figures; needs: pip install matplotlib (not in requirements.txt)
```
Gazebo: see the top of `gazebo_check.py`.
