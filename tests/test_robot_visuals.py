"""Robot looks (tools/robot_sdf.py). Run: python3 tests/test_robot_visuals.py

1. The default `simple` look is the v1.1 robot exactly: its full SDF equals tests/data/robot_v1.1_simple.sdf, written by
   the v1.1 generator. So evaluation and reproduction runs are unchanged.
2. For the `tortoisebot` look, with every <visual> removed the SDF equals tests/data/robot_nonvisual_reference.sdf (also
   from v1.1): inertia, collisions, sensors and plugins are unchanged.
3. gpu_lidar ray-casts against visuals: in the `tortoisebot` look, apart from the original lidar_body cylinder and the tag
   board, no visual may reach into robot_sdf.VISUAL_KEEP_OUT (band around the 0.17 m scan plane) or above the tag board.
   (The overhead camera also sees visuals; its small effect is measured by tools/check_robot_visuals.py in Gazebo.)
Regenerate the references only for a deliberate physics change: python3 tests/test_robot_visuals.py --write-reference
"""
import math
import os
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import robot_sdf as R

REF = ROOT / "tests" / "data" / "robot_nonvisual_reference.sdf"
REF_SIMPLE = ROOT / "tests" / "data" / "robot_v1.1_simple.sdf"
POSES = [("r1", "red", 0.5, -0.3, 0.7, 0), ("r3", "blue", -1.0, 0.4, -2.1, 2), ("r9", "yellow", 0.0, 0.0, 0.0, None)]


def strip_visuals(sdf):
    """SDF text without <visual> elements, whitespace-normalised."""
    s = re.sub(r"<visual\b.*?</visual>", "", sdf, flags=re.S)
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def generate(look="tortoisebot"):
    return "\n".join(strip_visuals(R.robot_sdf(n, c, x, y, yaw, tag_id=t, look=look)) for n, c, x, y, yaw, t in POSES)


def generate_full(look="simple"):
    """Full SDF; the repo path (tag textures are file:// URIs) becomes {ROOT} so the reference works in any clone."""
    return "".join(R.robot_sdf(n, c, x, y, yaw, tag_id=t, look=look) for n, c, x, y, yaw, t in POSES).replace(
        str(ROOT), "{ROOT}")


if "--write-reference" in sys.argv:
    REF.parent.mkdir(exist_ok=True)
    REF.write_text(generate() + "\n")
    REF_SIMPLE.write_text(generate_full())
    print("wrote", REF, REF_SIMPLE)
    sys.exit(0)

assert R.LOOK == "simple" or "SNR_LOOK" in os.environ, "default look must be simple"
assert generate_full("simple") == REF_SIMPLE.read_text(), "the default (simple) robot is no longer the v1.1 robot"
assert generate("tortoisebot") + "\n" == REF.read_text(), "non-visual robot SDF changed (physics/sensors/plugins must stay identical)"


def z_extent(vis):
    """(zmin, zmax) of a base_link visual in the robot frame (only roll/pitch of 0 or +-90 deg are used)."""
    p = [float(v) for v in (vis.findtext("pose") or "0 0 0 0 0 0").split()]
    z, roll, pitch = p[2], p[3], p[4]
    g = vis.find("geometry")[0]
    upright = abs(roll) < 1e-6 and abs(pitch) < 1e-6
    if g.tag == "box":
        sx, sy, sz = (float(v) for v in g.findtext("size").split())
        half = sz / 2 if upright else (sx / 2 if abs(pitch) > 1 else sy / 2)
    elif g.tag == "cylinder":
        r, length = float(g.findtext("radius")), float(g.findtext("length"))
        half = length / 2 if upright else r
    elif g.tag == "sphere":
        half = float(g.findtext("radius"))
    else:  # plane / mesh: not used by this generator
        raise AssertionError(f"unexpected geometry {g.tag} in {vis.get('name')}")
    return z - half, z + half


lo, hi = R.VISUAL_KEEP_OUT
for n, c, x, y, yaw, t in POSES:
    model = ET.fromstring(R.robot_sdf(n, c, x, y, yaw, tag_id=t, look="tortoisebot"))
    base = model.find("link[@name='base_link']")
    for vis in base.findall("visual"):
        name = vis.get("name")
        if name in ("lidar_body", "tag"):
            continue
        z0, z1 = z_extent(vis)
        assert z1 <= lo + 1e-9 or z0 >= hi - 1e-9, f"{name} ({z0:.3f}-{z1:.3f} m) enters the lidar keep-out band"
        assert z1 <= R.TAG_Z, f"{name} rises above the tag board"
    for side in ("left_wheel", "right_wheel"):  # wheel visuals: wheel frame is rolled, so extent is radius around wr
        for vis in model.find(f"link[@name='{side}']").findall("visual"):
            g = vis.find("geometry")[0]
            reach = float(g.findtext("radius")) if g.tag == "cylinder" else math.hypot(
                *[float(v) for v in g.findtext("size").split()[:2]])
            px, py = (float(v) for v in vis.findtext("pose", "0 0 0").split()[:2]) if vis.findtext("pose") else (0, 0)
            assert R.CFG["wheel_radius"] + math.hypot(px, py) + reach <= lo, f"{side}/{vis.get('name')} too tall"
    # lidar_body and the tag board are exactly as in v1.1
    for name in ("lidar_body", "tag"):
        v = base.find(f"visual[@name='{name}']")
        assert (v is not None) == (name == "lidar_body" or t is not None), name

ref_lidar = ('<geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>'
             .format(r=R.CFG["lidar_radius"], h=R.CFG["lidar_height"]))
assert ref_lidar in re.sub(r">\s+<", "><", R.robot_sdf("r1", "red", 0, 0, 0, look="tortoisebot")), "lidar_body changed"
print("robot visual tests passed (default robot = v1.1 exactly; tortoisebot look: physics unchanged, nothing new near the"
      " scan plane or above the tag board)")
