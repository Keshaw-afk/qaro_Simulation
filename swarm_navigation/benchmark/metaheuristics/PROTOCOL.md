# Protocol: tuning the rule controller with RSA, HBA and SSA

Written on 2026-12-24 **before any search result was produced**. Deviations are appended at the end, never edited in.

## Question
Can the Reptile Search (RSA), Honey Badger (HBA) or Squirrel Search (SSA) algorithm find better settings for the hand-written
controller (`../rule.py`) than (a) random search with the same budget and (b) the author's 50-set grid search?

## Search space (5 numbers)
| Setting | Range | Author's value | Meaning |
|---|---|---|---|
| horizon | 0.3 - 2.0 s | 0.7 | how far ahead a motion is predicted |
| margin | 0 - 0.08 m | 0.02 | smallest allowed predicted gap |
| w_clear | 0 - 5 | 2.0 | reward for staying clear |
| w_head | 0 - 1 | 0.1 | reward for facing the goal |
| w_speed | 0 - 1 | 0.2 | reward for speed |

`w_prog` stays 2.0: the controller takes the best weighted sum, so scaling all four weights changes nothing. `steps` stays 8:
it is only the resolution of the prediction. The author's grid searched four of these five (not w_speed).

## Fitness
success - 0.5 x collision (the benchmark's own selection score), safety layer on, 2D simulator, on 50 fixed layouts spread
over the training seeds 1000-2899 (`TRAIN_IDX[::38]`), the same for every method.

## Budget and fairness
- Population 8, 8 iterations: 72 evaluations per run (SSA 64: it does not re-evaluate its unchanged best). 5 seeds per method.
- For a given seed all methods start from the same 8 random settings. No method's own parameters are tuned.
- The author's settings are never given to any method.

## Selection and test
1. Each run returns the settings with the best fitness. All 20 are evaluated on validation layouts (seeds 2900-2999).
2. Each method's winner = its best run by validation score. The overall winner = best validation score of RSA, HBA and SSA.
3. Only then: test layouts 100-199, safety layer on and off, once, all 20 runs and the author's settings.
   95% intervals: paired bootstrap over layouts. A difference is claimed only if its interval excludes zero.
   The author's settings were chosen on the validation layouts, so validation favours them; the test layouts are fair.
4. Gazebo, layouts 100-119, safety layer on: the overall winner and the author's settings, both on this machine.

The result is reported whatever it is, including "no better than random search".
