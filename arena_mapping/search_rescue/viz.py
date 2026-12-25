"""Draw the team's live map with OpenCV (used by the 2D videos and the Gazebo live view)."""
import cv2
import numpy as np

import brain as B
import scenario as S

SC = 5                      # screen pixels per 5 cm grid cell
COL = [(40, 40, 220), (0, 140, 255), (230, 80, 20), (20, 200, 225)]   # red, orange, blue, yellow robots (BGR)


def px(x, y):
    return int((x + S.W / 2) / B.RES * SC), int((S.H / 2 - y) / B.RES * SC)


def draw(b, poses, active, victims, found_t, t, title="", show_hidden=False):
    m = np.full((B.NY, B.NX, 3), 70, np.uint8)                    # unknown
    m[b.map.free] = (205, 205, 205)                               # mapped, not searched yet
    m[b.map.searched] = (225, 245, 225)                           # searched
    m[b.map.occ] = (30, 30, 30)                                   # obstacle
    img = cv2.resize(m[::-1], None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST)
    for i, (x, y, yaw) in enumerate(poses):
        if active[i] and b.paths[i] is not None:
            cv2.polylines(img, [np.array([px(*q) for q in b.paths[i]])], False, COL[i], 2, cv2.LINE_AA)
            cv2.drawMarker(img, px(*b.targets[i]), COL[i], cv2.MARKER_TILTED_CROSS, 16, 2)
    for v, f in zip(victims, found_t):
        if f is not None or show_hidden:
            cv2.circle(img, px(*v), 9, (60, 160, 40) if f is not None else (170, 60, 170), -1 if f is not None else 2, cv2.LINE_AA)
    for i, (x, y, yaw) in enumerate(poses):
        cv2.circle(img, px(x, y), 10, COL[i], -1, cv2.LINE_AA)
        cv2.line(img, px(x, y), px(x + 0.16 * np.cos(yaw), y + 0.16 * np.sin(yaw)), (0, 0, 0), 2, cv2.LINE_AA)
        if not active[i]:
            cv2.drawMarker(img, px(x, y), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 24, 3)
    bar = np.full((40, img.shape[1], 3), 25, np.uint8)
    n = sum(f is not None for f in found_t)
    cv2.putText(bar, f"{title}  t = {t:5.1f} s   victims found {n}/{len(victims)}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])
