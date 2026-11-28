"""SDF for one TortoiseBot-style differential-drive robot. All dimensions come from config/robot.yaml.

Two looks with identical physics and sensors (choose with SNR_LOOK or the `look` argument):
  simple       (default) the v1.1 robot: one coloured cylinder chassis. Evaluation, benchmark and reproduction use it, so
               published numbers reproduce exactly; its SDF is byte-identical to v1.1 (tests/test_robot_visuals.py).
  tortoisebot  stacked plates, standoffs, Pi, camera, motors, caster, spoked rims, modelled on the RigBetel Labs
               TortoiseBot. Used for live watching, demos, comparison videos and the desktop app. The lidar sees exactly
               the same as with `simple`, but the overhead tag camera's robot detections shift slightly (<1 mm, up to
               about 1 deg), so runs can differ by a step from the published ones (tools/check_robot_visuals.py).
"""
import math
import os
import pathlib

import yaml

import tags

CFG = yaml.safe_load((pathlib.Path(__file__).parent.parent / "config" / "robot.yaml").read_text())

COLORS = {  # chassis colours from the spec; wheels and lidar are always black
    "red": (0.85, 0.05, 0.05), "orange": (1.0, 0.5, 0.0),
    "blue": (0.05, 0.2, 0.9), "yellow": (0.95, 0.85, 0.05),
}


def _rgba(c):
    return f"{c[0]} {c[1]} {c[2]} 1"


def _cyl_inertia(m, r, h):  # about the cylinder axis / transverse
    return 0.5 * m * r * r, m * (3 * r * r + h * h) / 12


TAG_BOARD, TAG_Z = 0.12, 0.195  # tag board sits above the lidar scan plane (0.17 m), so it never blocks the scan
LOOKS = ("simple", "tortoisebot")
LOOK = os.environ.get("SNR_LOOK", "simple")  # default look; see the module docstring

# ---- Appearance (visual only) -------------------------------------------------------------------------------------
# Modelled on the RigBetel Labs TortoiseBot (photos in my_gifts/physical_robot_photos and RigBetel's product render):
# three stacked plates on brass standoffs, lidar on the top plate, Raspberry Pi + camera module, yellow BO gear motors
# under the bottom plate, battery, rear ball caster, tyres on spoked rims. Built from our own primitives (RigBetel's
# meshes carry no licence, so none are copied); their published dimensions only served as a reference.
# The spec wants the chassis in the robot's colour and wheels + lidar black, so the plates take the robot colour.
# Two sensors see VISUALS: gpu_lidar ray-casts against them, and the overhead tag camera renders them. Nothing new may
# enter the band around the scan plane (lidar_z = 0.17 m) or rise above the tag board: tests/test_robot_visuals.py checks
# that and that every collision/inertial/sensor/plugin element is unchanged; tools/check_robot_visuals.py checks in
# Gazebo that the lidar scans are identical. The camera's robot detections do shift slightly, hence the `simple` default.
VISUAL_KEEP_OUT = (0.155, 0.200)  # z band reserved for the original lidar_body cylinder and the tag board
PLATE_HALF, PLATE_CORNER, PLATE_T = 0.080, 0.035, 0.003  # rounded-square plates inside the 0.095 m collision cylinder
PLATE_Z = (0.045, 0.098, 0.147)  # bottom / middle / top plate (bottom face); top plate ends at 0.150 = old chassis top
WHEEL_NOTCH = (0.040, 0.058)  # bottom plate: |x| < 0.040 keeps |y| < 0.058 so the wheels (|y| 0.065-0.090) stay free
STANDOFF_XY, STANDOFF_R = 0.060, 0.0025
BRASS = "0.72 0.56 0.25 1"
PCB_GREEN, SILVER, DARK = "0.05 0.35 0.15 1", "0.70 0.70 0.72 1", "0.10 0.10 0.10 1"
MOTOR_YELLOW = "0.78 0.68 0.30 1"  # muted, so the yellow robot still reads as yellow from its plates
BATTERY = "0.18 0.18 0.20 1"  # dark grey (orange in RigBetel's render; would blur the orange robot's identity)
RIM = "0.12 0.12 0.12 1"  # wheels stay black per spec; the rim is a slightly lighter black so the spokes show


def _mat(rgba):
    return f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>"


def _box(name, x, y, z, sx, sy, sz, rgba, yaw=0.0):
    """Box visual centred at (x, y, z)."""
    return (f'<visual name="{name}"><pose>{x} {y} {z} 0 0 {yaw}</pose><geometry><box><size>{sx} {sy} {sz}</size></box>'
            f'</geometry>{_mat(rgba)}</visual>')


def _cyl(name, x, y, z, r, length, rgba, roll=0.0, pitch=0.0):
    """Cylinder visual centred at (x, y, z); axis along z unless rolled/pitched."""
    return (f'<visual name="{name}"><pose>{x} {y} {z} {roll} {pitch} 0</pose><geometry><cylinder><radius>{r}</radius>'
            f'<length>{length}</length></cylinder></geometry>{_mat(rgba)}</visual>')


def _sphere(name, x, y, z, r, rgba):
    """Sphere visual centred at (x, y, z)."""
    return (f'<visual name="{name}"><pose>{x} {y} {z} 0 0 0</pose><geometry><sphere><radius>{r}</radius></sphere>'
            f'</geometry>{_mat(rgba)}</visual>')


def _plate(name, z0, rgba, notch=False):
    """Rounded-square plate (two crossed boxes + four corner discs); optional side notches for the wheels."""
    h, c, t = PLATE_HALF, PLATE_CORNER, PLATE_T
    zc = z0 + t / 2
    parts = [_cyl(f"{name}_c{i}", sx * (h - c), sy * (h - c), zc, c, t, rgba)
             for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    if not notch:
        parts += [_box(f"{name}_x", 0, 0, zc, 2 * h, 2 * (h - c), t, rgba),
                  _box(f"{name}_y", 0, 0, zc, 2 * (h - c), 2 * h, t, rgba)]
    else:  # front and rear wings span the full width, the middle strip stays clear of the wheels
        nx, ny = WHEEL_NOTCH
        wing = h - nx
        parts += [_box(f"{name}_mid", 0, 0, zc, 2 * h, 2 * ny, t, rgba)]
        for s, tag in ((1, "f"), (-1, "r")):
            parts += [_box(f"{name}_{tag}x", s * (nx + wing / 2), 0, zc, wing, 2 * (h - c), t, rgba),
                      _box(f"{name}_{tag}y", s * (nx + (wing - c) / 2), 0, zc, wing - c, 2 * h, t, rgba)]
    return "\n      ".join(parts)


def _body_visuals(c, col):
    """All base_link visuals except lidar_body and the tag board (which keep their original definitions)."""
    v = [_plate(f"plate{i}", z, col, notch=(i == 0)) for i, z in enumerate(PLATE_Z)]
    zb, zt = PLATE_Z[0] + PLATE_T, PLATE_Z[2]  # standoffs run from the bottom plate to the top plate only
    v += [_cyl(f"standoff{i}", sx * STANDOFF_XY, sy * STANDOFF_XY, (zb + zt) / 2, STANDOFF_R, zt - zb, BRASS)
          for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    wr = c["wheel_radius"]
    for s, side in ((1, "l"), (-1, "r")):  # BO gear motors hang under the bottom plate, shafts on the wheel axle
        v += [_box(f"motor_{side}", -0.012, s * 0.045, 0.034, 0.064, 0.022, 0.019, MOTOR_YELLOW),
              _cyl(f"motor_{side}_can", -0.052, s * 0.045, 0.034, 0.009, 0.020, SILVER, pitch=1.5707963)]
    cx = c["caster_x"]  # rear ball caster: steel ball in a housing on two posts (physics keeps its own collision sphere)
    v += [_cyl("caster_housing", cx, 0, 0.021, 0.014, 0.008, DARK),
          _sphere("caster_ball", cx, 0, 0.011, 0.011, SILVER)]
    v += [_cyl(f"caster_post{i}", cx, s * 0.009, (0.025 + PLATE_Z[0]) / 2, 0.002, PLATE_Z[0] - 0.025, BRASS)
          for i, s in enumerate((1, -1))]
    zb_top = PLATE_Z[0] + PLATE_T  # on the bottom plate: battery pack and motor driver
    v += [_box("battery", -0.030, 0, zb_top + 0.013, 0.070, 0.045, 0.026, BATTERY),
          _box("driver", 0.045, 0, zb_top + 0.006, 0.030, 0.040, 0.012, PCB_GREEN),
          _box("driver_heatsink", 0.045, 0, zb_top + 0.016, 0.018, 0.020, 0.010, DARK)]
    zm_top = PLATE_Z[1] + PLATE_T  # on the middle plate: Raspberry Pi 4 with its ports and heatsink
    v += [_box("pi_board", -0.010, 0, zm_top + 0.004, 0.085, 0.056, 0.0016, PCB_GREEN),
          _box("pi_usb", -0.048, -0.010, zm_top + 0.012, 0.017, 0.030, 0.015, SILVER),
          _box("pi_eth", -0.048, 0.017, zm_top + 0.011, 0.017, 0.016, 0.013, SILVER),
          _box("pi_heatsink", 0.005, 0, zm_top + 0.010, 0.020, 0.020, 0.010, DARK),
          _box("pi_gpio", -0.010, 0.025, zm_top + 0.008, 0.050, 0.005, 0.008, DARK)]
    # camera module at the front, between the middle and top plates, looking forward
    v += [_box("camera_holder", 0.072, 0, 0.122, 0.006, 0.030, 0.034, DARK),
          _box("camera_pcb", 0.076, 0, 0.122, 0.002, 0.025, 0.024, PCB_GREEN),
          _cyl("camera_lens", 0.080, 0, 0.124, 0.004, 0.006, DARK, pitch=1.5707963)]
    v.append(_cyl("lidar_mount", c["lidar_x"], 0, PLATE_Z[2] + PLATE_T + 0.0015, 0.030, 0.003, DARK))
    return "\n      ".join(v)


def _wheel_visuals(c):
    """Tyre (the original black cylinder visual) plus a rim with five spokes on the outer face."""
    wr, ww = c["wheel_radius"], c["wheel_width"]
    v = [f'<visual name="rim"><pose>0 0 0 0 0 0</pose><geometry><cylinder><radius>{wr * 0.62}</radius>'
         f'<length>{ww + 0.001}</length></cylinder></geometry>{_mat(RIM)}</visual>']
    for k in range(5):  # spokes, in the wheel's local frame (axis = z)
        a = 2 * math.pi * k / 5
        r = wr * 0.42
        v.append(f'<visual name="spoke{k}"><pose>{r * 0.5 * math.cos(a):.5f} {r * 0.5 * math.sin(a):.5f} 0 0 0 {a}</pose>'
                 f'<geometry><box><size>{r} 0.004 {ww + 0.002}</size></box></geometry>{_mat(DARK)}</visual>')
    v.append(f'<visual name="hub"><geometry><cylinder><radius>0.006</radius><length>{ww + 0.003}</length></cylinder>'
             f'</geometry>{_mat(SILVER)}</visual>')
    return "\n      ".join(v)


def robot_sdf(name, color, x, y, yaw, tag_id=None, look=None):
    look = look or LOOK
    assert look in LOOKS, f"SNR_LOOK must be one of {LOOKS}, not {look!r}"
    c = CFG
    ch = c["chassis_z_top"] - c["chassis_z_bottom"]
    chz = c["chassis_z_bottom"] + ch / 2
    izz, ixx = _cyl_inertia(c["base_mass"], c["chassis_radius"], ch)
    wr, ww, wm = c["wheel_radius"], c["wheel_width"], c["wheel_mass"]
    wizz, wixx = _cyl_inertia(wm, wr, ww)
    hs = c["wheel_separation"] / 2
    col = _rgba(COLORS[color])
    black = "0.02 0.02 0.02 1"
    lz = c["lidar_z"]
    if look == "simple":  # v1.1 visuals, character for character
        body = f"""<visual name="chassis"><pose>0 0 {chz} 0 0 0</pose>
        <geometry><cylinder><radius>{c['chassis_radius']}</radius><length>{ch}</length></cylinder></geometry>
        <material><ambient>{col}</ambient><diffuse>{col}</diffuse></material></visual>"""
        wheel_extra = ""
    else:
        body, wheel_extra = _body_visuals(c, col), "\n      " + _wheel_visuals(c)

    def wheel(side, ysign):
        return f"""
    <link name="{side}_wheel">
      <pose relative_to="base_link">0 {ysign * hs} {wr} -1.5707963 0 0</pose>
      <inertial><mass>{wm}</mass><inertia><ixx>{wixx}</ixx><iyy>{wixx}</iyy><izz>{wizz}</izz></inertia></inertial>
      <visual name="v"><geometry><cylinder><radius>{wr}</radius><length>{ww}</length></cylinder></geometry>
        <material><ambient>{black}</ambient><diffuse>{black}</diffuse></material></visual>{wheel_extra}
      <collision name="c"><geometry><cylinder><radius>{wr}</radius><length>{ww}</length></cylinder></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
    </link>
    <joint name="{side}_wheel_joint" type="revolute">
      <parent>base_link</parent><child>{side}_wheel</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
    </joint>"""

    return f"""
  <model name="{name}">
    <pose>{x} {y} 0 0 0 {yaw}</pose>
    <link name="base_link">
      <inertial><pose>{c['com_x']} 0 {chz} 0 0 0</pose><mass>{c['base_mass']}</mass>
        <inertia><ixx>{ixx}</ixx><iyy>{ixx}</iyy><izz>{izz}</izz></inertia></inertial>
      {body}
      <collision name="chassis_col"><pose>0 0 {chz} 0 0 0</pose>
        <geometry><cylinder><radius>{c['chassis_radius']}</radius><length>{ch}</length></cylinder></geometry></collision>
      <visual name="lidar_body"><pose>{c['lidar_x']} 0 {lz} 0 0 0</pose>
        <geometry><cylinder><radius>{c['lidar_radius']}</radius><length>{c['lidar_height']}</length></cylinder></geometry>
        <material><ambient>{black}</ambient><diffuse>{black}</diffuse></material></visual>
      {tags.board_visual('tag', TAG_BOARD, 0, 0, TAG_Z, tag_id) if tag_id is not None else ''}
      <collision name="caster_col"><pose>{c['caster_x']} 0 {wr} 0 0 0</pose>
        <geometry><sphere><radius>{wr}</radius></sphere></geometry>
        <surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface></collision>
      <sensor name="lidar" type="gpu_lidar">
        <pose>{c['lidar_x']} 0 {lz} 0 0 0</pose>
        <topic>/{name}/scan</topic>
        <update_rate>{c['lidar_rate_hz']}</update_rate>
        <always_on>true</always_on>
        <lidar>
          <scan><horizontal><samples>{c['lidar_samples']}</samples><resolution>1</resolution>
            <min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
          <range><min>{c['lidar_min_range']}</min><max>{c['lidar_max_range']}</max><resolution>0.01</resolution></range>
        </lidar>
      </sensor>
    </link>{wheel('left', 1)}{wheel('right', -1)}
    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>left_wheel_joint</left_joint><right_joint>right_wheel_joint</right_joint>
      <wheel_separation>{c['wheel_separation']}</wheel_separation>
      <wheel_radius>{wr}</wheel_radius>
      <max_linear_velocity>{c['max_linear_speed']}</max_linear_velocity>
      <min_linear_velocity>{-c['max_linear_speed']}</min_linear_velocity>
      <max_angular_velocity>{c['max_angular_speed']}</max_angular_velocity>
      <min_angular_velocity>{-c['max_angular_speed']}</min_angular_velocity>
      <topic>/{name}/cmd_vel</topic><odom_topic>/{name}/odom</odom_topic>
      <tf_topic>/{name}/tf</tf_topic>
      <frame_id>{name}/odom</frame_id><child_frame_id>{name}/base_link</child_frame_id>
      <odom_publisher_frequency>50</odom_publisher_frequency>
    </plugin>
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/{name}/joint_states</topic>
      <joint_name>left_wheel_joint</joint_name><joint_name>right_wheel_joint</joint_name>
    </plugin>
  </model>"""
