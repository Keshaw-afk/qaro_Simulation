# Search and rescue: protocol (fixed before the test runs)

**Question.** Four robots enter an unknown 8 x 6 m arena together and must find six hidden victims. Does choosing the team's search
targets with the Reptile Search (RSA), Honey Badger (HBA) or Squirrel Search (SSA) algorithm find them sooner than simple rules?

**Mission** (`scenario.py`). Obstacles from the project's big-arena generator, entrance at a random corner, six victims on reachable
floor at least 2 m from the entrance. A victim is found when a robot is within 1 m with a clear line of sight (scored from ground
truth; this stands in for a victim sensor the robots do not have). The mission ends when all are found or after 240 s. A robot that
touches anything stops for good and stays as an obstacle; the others go on.

**What the robots know.** Arena size, entrance, own and other robots' positions (overhead camera), lidar (2 m), speeds. Not the
obstacles, not the victims. The map, paths, driving (rule controller with the RSA-tuned settings `rsa_s3`) and safety layer are
the same for every method; only the choice of targets differs. With the camera giving positions this is mapping, not SLAM.

**Methods** (`planners.py`). `nearest`; `nearest_coord` (nearest, taking turns, skipping claimed floor); `greedy` on the team score;
`random`, `rsa`, `hba`, `ssa` searching the same team score with 156 evaluations per decision (SSA 144), the same starting guesses
and the same encoding (x, y per robot). Axes are mirrored at random at each decision because RSA and HBA are drawn toward zero.

**Settings, chosen on development arenas 5000-5015 only.** Distance scale D = 3 m (from 1.5, 3, 6: best mean over the five methods that
use the score; greedy alone did best with 6). Nearest rules ignore spots that show less than 0.45 of what the best spot shows (from
0.15, 0.3, 0.45, 0.8: best mean of the two rules; without this they are about three times slower).

**Test, run once.** 2D arenas 6000-6099, one run for the deterministic rules, three seeds for the four searchers (averaged per arena).
- Primary measure: time until all victims are found (240 s if not all are).
- Also: share of missions with all found, mean time per victim, floor searched after 20 s, robots that collided, distance driven.
- RSA, HBA and SSA are each compared with `nearest_coord`, `greedy` and `random`: mean paired difference, 95% bootstrap interval over arenas.
  Nine comparisons, no correction: one interval barely excluding zero is weak evidence.
- Decision quality separately (`decisions.py`): all methods on the same saved decisions (arenas 5500-5509), score relative to the best known plan.

**Gazebo.** Arenas 6000-6009, all seven methods, one run each: same measures. Start-up failures are retried (up to 3 attempts) and reported.

**SLAM (exploratory).** Afterwards, camera positions are replaced by noisy odometry plus lidar-to-map matching; developed on arenas
5000-5015, reported on 6000-6019. Not part of the comparison above.

## Addition: random starts (fixed after the corner results, before the random-start test runs)
**Question.** The team starting together in one corner was called convenient. Do the results hold when every robot starts at its own random place?

**Setup** (`SR_START=random`). Same arenas and victims as before; only the start poses change. Each robot is placed uniformly on the same reachable floor with a random heading,
at least 1.0 m from other robots, 0.30 m from obstacles and walls, and 1.2 m from victims so that none is found at time 0. No setting is retuned. The start poses are known (camera).

**Test.** 2D: arenas 6000-6099, all seven methods, same number of runs as before. Gazebo (stepped): arenas 6000-6009, RSA, HBA, SSA and greedy, one run each.
Measures and comparisons as above, plus the paired difference random start minus corner start for each method.
