"""Gazebo check that the TortoiseBot look does not change what the lidars see, and how much it moves the camera's detections.

gpu_lidar ray-casts against visuals, so a new visual part could change other robots' scans. This spawns the same
close-packed four-robot scenes twice, once with the current tools/robot_sdf.py in the `tortoisebot` look and once with
the generator from a reference git revision (default: the v1.1 release tag, plain cylinder robots), and requires every
robot's 360-beam scan to be identical. The overhead tag camera also renders visuals: its robot detections are compared
and the largest position/heading shift is reported (known to be small but non-zero, which is why evaluations default to
the `simple` look). Headless, own GZ_PARTITION. Run from swarm_navigation/ with ROS/Gazebo available:
    python3 tools/check_robot_visuals.py [REF_REVISION]
"""
import importlib.util
import math
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import gen_world
import layout as L
import vision
from gzsim import GzSim

ROOT = pathlib.Path(__file__).resolve().parent.parent
REF = sys.argv[1] if len(sys.argv) > 1 else "v1.1-goal-navigation-mk1"
NAMES = [f"r{i}" for i in range(1, 5)]
os.environ.setdefault("GZ_PARTITION", "snr_visual_check")
# robots 0.3-0.6 m apart at mixed headings, so every robot has the others' bodies at many angles within lidar range
SCENES = [
    [(-0.3, 0.0, 0.0), (0.3, 0.0, math.pi), (0.0, 0.45, -math.pi / 2), (0.0, -0.45, 0.6)],
    [(-0.5, -0.4, 0.8), (0.1, -0.2, 2.5), (-0.2, 0.35, -1.2), (0.45, 0.4, -2.6)],
]


def reference_robot_sdf():
    """robot_sdf() from the reference revision, loaded as a module that resolves its config like the original."""
    def show(path):
        return subprocess.run(["git", "show", f"{REF}:{path}"], cwd=ROOT, capture_output=True, text=True)
    r = show("./tools/robot_sdf.py")  # relative to this project folder (layout since the multi-project split)
    if r.returncode:
        r = show("tools/robot_sdf.py")  # revisions before the split (e.g. the v1.1 tag) had the project at the repo root
    r.check_returncode()
    src = r.stdout
    path = ROOT / "tools" / "_robot_sdf_reference.py"  # must live in tools/ so its config path and imports resolve
    path.write_text(src)
    try:
        spec = importlib.util.spec_from_file_location("_robot_sdf_reference", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        path.unlink()
    return mod.robot_sdf


def scans(scene, robot_sdf_fn):
    """Scans of all four robots after the world settles (robots are never commanded)."""
    gen_world.robot_sdf = robot_sdf_fn
    lay = L.Layout(seed=0, obstacles=[], starts=scene, goals=[(1.5, 1.0), (1.5, -1.0), (-1.5, 1.0), (-1.5, -1.0)])
    sdf = pathlib.Path(tempfile.gettempdir()) / "check_robot_visuals.sdf"
    sdf.write_text(gen_world.world_sdf(lay))
    p = subprocess.Popen(["gz", "sim", "-s", "--headless-rendering", str(sdf)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        sim = GzSim(NAMES, camera=True)
        sim.step(40)  # the overhead camera and lidars tick every 20 steps, as in rl/eval_gazebo.py
        sim.wait_for(lambda: sim._image is not None, 30, "overhead image")  # wait_for holds the lock image() takes
        out = {n: list(sim.scan(n)) for n in NAMES}
        out["camera"] = vision.detect(sim.image())  # what the policy gets as positions/headings
        return out
    finally:
        p.terminate()
        p.wait(timeout=20)


import functools
current, reference = functools.partial(gen_world.robot_sdf, look="tortoisebot"), reference_robot_sdf()
ok = True
for k, scene in enumerate(SCENES):
    a, b = scans(scene, reference), scans(scene, current)
    for n in NAMES:
        diff = [i for i, (x, y) in enumerate(zip(a[n], b[n])) if not (x == y or (math.isinf(x) and math.isinf(y)))]
        hits = sum(math.isfinite(v) for v in b[n])
        print(f"scene {k} {n}: {hits} beams hit something, {len(diff)} beams differ from {REF}"
              + (f" (first: {diff[:5]})" if diff else ""))
        ok &= not diff and len(a[n]) == len(b[n]) == 360
    ra, rb = a["camera"]["robots"], b["camera"]["robots"]
    ok &= sorted(ra) == sorted(rb) == [0, 1, 2, 3] and a["camera"]["goals"] == b["camera"]["goals"]
    dpos = max(math.hypot(ra[i][0] - rb[i][0], ra[i][1] - rb[i][1]) for i in ra)
    dyaw = max(abs((ra[i][2] - rb[i][2] + math.pi) % (2 * math.pi) - math.pi) for i in ra)
    print(f"scene {k} overhead camera: all tags found, goals identical; robot detections shifted by up to "
          f"{dpos * 1000:.2f} mm and {math.degrees(dyaw):.2f} deg")
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
