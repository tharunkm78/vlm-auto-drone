"""
Pure camera geometry (no Webots, no torch) so it can be unit-tested.

Webots camera convention (ENU world, FLU body): a camera looks along its +x axis,
image right = -y (camera's right), image down = -z.
"""

import math

DEFAULT_FOV = 1.2   # rad, horizontal field of view of all three cameras


def focal_px(img_w: int, fov: float = DEFAULT_FOV) -> float:
    """Focal length in pixels for a pinhole camera with horizontal FOV `fov`."""
    return (img_w / 2.0) / math.tan(fov / 2.0)


def down_pixel_to_ground(u, v, img_w, img_h, x, y, alt, yaw,
                         fov=DEFAULT_FOV, cam_below_body=0.12):
    """
    Down-camera pixel -> ground (x, y).
    The down camera is the body camera pitched +90 deg: image up = drone forward,
    image right = drone right. Height above ground = altitude - camera offset.
    """
    h = max(alt - cam_below_body, 0.5)
    f = focal_px(img_w, fov)
    fwd = -(v - img_h / 2.0) * h / f
    left = -(u - img_w / 2.0) * h / f
    return (x + fwd * math.cos(yaw) - left * math.sin(yaw),
            y + fwd * math.sin(yaw) + left * math.cos(yaw))


def fwd_pixel_to_ground(u, v, img_w, img_h, x, y, alt, yaw, tilt, fov=DEFAULT_FOV):
    """
    Forward (gimbal) camera pixel -> ground point by intersecting the pixel ray with z = 0.
    `tilt` = gimbal pitch, positive = looking down. Returns (gx, gy, horizontal_distance)
    or None if the ray does not hit the ground (pixel above the horizon).
    """
    f = focal_px(img_w, fov)
    cx, cy, cz = 1.0, -(u - img_w / 2.0) / f, -(v - img_h / 2.0) / f   # camera frame (fwd, left, up)
    c, s = math.cos(tilt), math.sin(tilt)
    rx, rz = cx * c + cz * s, -cx * s + cz * c                          # pitch down by tilt
    if rz > -1e-3:
        return None
    k = alt / -rz
    bx, by = rx * k, cy * k
    return (x + bx * math.cos(yaw) - by * math.sin(yaw),
            y + bx * math.sin(yaw) + by * math.cos(yaw),
            math.hypot(bx, by))


def location_agreement(cands, kind, point, t, radius=4.0, window=20.0):
    """
    Two independent sightings must agree on *where* a hazard is before it is flagged.
    cands: {kind: [(x, y, t), ...]} recent single sightings. Returns (agreed_point or None, cands).
    The agreed point is the mean of the two sightings.
    """
    keep = [c for c in cands.get(kind, []) if t - c[2] <= window]
    for c in keep:
        if math.hypot(c[0] - point[0], c[1] - point[1]) <= radius:
            rest = [k for k in keep if k is not c]
            out = dict(cands); out[kind] = rest
            return ((c[0] + point[0]) / 2, (c[1] + point[1]) / 2), out
    out = dict(cands); out[kind] = keep + [(point[0], point[1], t)]
    return None, out
