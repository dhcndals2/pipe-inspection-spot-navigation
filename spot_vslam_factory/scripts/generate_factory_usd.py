"""Generate a richer industrial factory USDA map with diverse colors and obstacles."""

import math
from pathlib import Path

OUTPUT = Path("/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda")

COL = {
    "floor_main": (0.60, 0.61, 0.62),
    "floor_lane": (0.28, 0.33, 0.38),
    "floor_loading": (0.42, 0.42, 0.40),
    "stripe_yellow": (0.93, 0.78, 0.14),
    "stripe_white": (0.90, 0.90, 0.90),
    "wall_top": (0.83, 0.84, 0.86),
    "wall_base": (0.55, 0.56, 0.58),
    "steel_dark": (0.29, 0.31, 0.34),
    "steel_mid": (0.47, 0.49, 0.52),
    "guard_rail": (0.96, 0.86, 0.08),
    "pipe_orange": (0.95, 0.45, 0.10),
    "pipe_blue": (0.22, 0.52, 0.86),
    "pipe_green": (0.23, 0.69, 0.36),
    "pallet": (0.59, 0.44, 0.28),
    "crate_blue": (0.25, 0.44, 0.73),
    "crate_red": (0.68, 0.28, 0.22),
    "barrel": (0.16, 0.24, 0.58),
    "rough_dark": (0.30, 0.32, 0.35),
    "rough_mid": (0.48, 0.50, 0.54),
    "rough_light": (0.78, 0.80, 0.84),
    "stair_dark": (0.16, 0.13, 0.08),
    "stair_light": (0.95, 0.86, 0.36),
    "grade_up_a": (0.86, 0.33, 0.10),
    "grade_up_b": (0.98, 0.72, 0.14),
    "grade_down_a": (0.23, 0.48, 0.76),
    "grade_down_b": (0.39, 0.66, 0.88),
}

SPAWN_POINT = (-26.0, 0.0)
GOAL_POINTS = [
    (28.0, 0.0),
    (18.3, -8.0),
    (2.533333, -7.333333),
    (-13.233333, -6.666667),
    (-29.0, -6.0),
    (-27.0, 4.0),
    (-14.0, 9.0),
    (5.0, 9.0),
    (20.0, 9.7),
]
SPAWN_CLEAR_RADIUS = 5.2
GOAL_CLEAR_RADIUS = 2.8

# Terrain keep-out regions (for obstacle placement only):
# keep obstacles off the return stair and grade tiles.
RETURN_STAIR_CENTER_X = -32.0
RETURN_STAIR_CENTER_Y = -0.6
RETURN_STAIR_DEPTH = 1.10
RETURN_STAIR_W = 6.4
RETURN_STAIR_PROFILE = [1, 2, 3, 4, 3, 2, 1]

GRADE_WP5 = (21.0, 8.5)
GRADE_WP6 = (28.0, 0.0)
GRADE_WP7 = (19.5, -7.0)
GRADE_PEAK_H = 0.20
GRADE_EDGE_H = 0.03
_G56_DX = GRADE_WP5[0] - GRADE_WP6[0]
_G56_DY = GRADE_WP5[1] - GRADE_WP6[1]
_G67_DX = GRADE_WP7[0] - GRADE_WP6[0]
_G67_DY = GRADE_WP7[1] - GRADE_WP6[1]
GRADE_L56 = max(1.0e-6, (_G56_DX * _G56_DX + _G56_DY * _G56_DY) ** 0.5)
GRADE_L67 = max(1.0e-6, (_G67_DX * _G67_DX + _G67_DY * _G67_DY) ** 0.5)
GRADE_E5 = (_G56_DX / GRADE_L56, _G56_DY / GRADE_L56)  # wp6 -> wp5
GRADE_E7 = (_G67_DX / GRADE_L67, _G67_DY / GRADE_L67)  # wp6 -> wp7
GRADE_SIDE_LEN = min(GRADE_L56, GRADE_L67)
GRADE_HALF_LEN = max(GRADE_L56, GRADE_L67)  # centered outer square half-side
GRADE_YAW_DEG = math.degrees(math.atan2(GRADE_E5[1], GRADE_E5[0]))
GRADE_TILE_W = 6.0  # legacy keep-zone helper width

# Pit terrain for route segment (train-like inverted profile):
# wp7 -> wp8 down-stairs, wp8 -> wp9 pit floor, wp9 -> wp10 up-stairs.
RAMP_WP7 = (18.3, -8.0)
RAMP_WP8 = (2.533333, -7.333333)
RAMP_WP9 = (-13.233333, -6.666667)
RAMP_WP10 = (-29.0, -6.0)
RAMP_PEAK_H = 0.6  # kept for compatibility: used as pit depth magnitude
RAMP_WIDTH = 6.8
RAMP_BODY_THICKNESS = 0.12
# Pit stair parameters
ROUTE_PIT_DEPTH = RAMP_PEAK_H
ROUTE_PIT_STEP_H = 0.10
ROUTE_PIT_STEP_OVERLAP = 0.08
ROUTE_PIT_STEP_SINK = 0.010

CLEAR_ZONES = [(SPAWN_POINT[0], SPAWN_POINT[1], SPAWN_CLEAR_RADIUS)] + [(gx, gy, GOAL_CLEAR_RADIUS) for gx, gy in GOAL_POINTS]


def _sample_segment_xy(p0: tuple[float, float], p1: tuple[float, float], ds: float) -> list[tuple[float, float]]:
    x0, y0 = p0
    x1, y1 = p1
    ll = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if ll <= 1.0e-6:
        return [p0]
    n = max(2, int(ll / max(0.2, ds)) + 1)
    out: list[tuple[float, float]] = []
    for i in range(n):
        t = float(i) / float(n - 1)
        out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


def _build_terrain_keep_zones() -> list[tuple[float, float, float]]:
    zones: list[tuple[float, float, float]] = []

    # Keep-out around return stair (step width + small margin).
    stair_n = len(RETURN_STAIR_PROFILE)
    stair_x0 = RETURN_STAIR_CENTER_X - 0.5 * (stair_n - 1) * RETURN_STAIR_DEPTH
    stair_x_min = stair_x0 - 0.5 * RETURN_STAIR_DEPTH
    stair_x_max = stair_x0 + (stair_n - 1) * RETURN_STAIR_DEPTH + 0.5 * RETURN_STAIR_DEPTH
    for x, y in _sample_segment_xy((stair_x_min, RETURN_STAIR_CENTER_Y), (stair_x_max, RETURN_STAIR_CENTER_Y), ds=0.9):
        zones.append((x, y, 0.5 * RETURN_STAIR_W + 0.45))

    # Keep-out around grade tiles (tile width + small margin).
    for x, y in _sample_segment_xy(GRADE_WP5, GRADE_WP6, ds=2.0):
        zones.append((x, y, 0.5 * GRADE_TILE_W + 0.65))
    for x, y in _sample_segment_xy(GRADE_WP6, GRADE_WP7, ds=2.0):
        zones.append((x, y, 0.5 * GRADE_TILE_W + 0.65))

    # Keep-out around route ramps (7->8 uphill, 8->9 flat bridge, 9->10 downhill)
    # so random obstacles/rough bumps do not block these lanes.
    ramp_keep_r = 0.5 * RAMP_WIDTH + 0.90
    for x, y in _sample_segment_xy(RAMP_WP7, RAMP_WP8, ds=1.2):
        zones.append((x, y, ramp_keep_r))
    for x, y in _sample_segment_xy(RAMP_WP8, RAMP_WP9, ds=1.2):
        zones.append((x, y, ramp_keep_r))
    for x, y in _sample_segment_xy(RAMP_WP9, RAMP_WP10, ds=1.2):
        zones.append((x, y, ramp_keep_r))

    return zones


TERRAIN_KEEP_ZONES = _build_terrain_keep_zones()
ALL_KEEP_ZONES = CLEAR_ZONES + TERRAIN_KEEP_ZONES


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx = bx - ax
    vy = by - ay
    ll = vx * vx + vy * vy
    if ll <= 1.0e-12:
        dx = px - ax
        dy = py - ay
        return (dx * dx + dy * dy) ** 0.5
    t = ((px - ax) * vx + (py - ay) * vy) / ll
    t = max(0.0, min(1.0, t))
    cx = ax + t * vx
    cy = ay + t * vy
    dx = px - cx
    dy = py - cy
    return (dx * dx + dy * dy) ** 0.5


def _in_terrain_keep_corridor(x: float, y: float, padding: float = 0.0) -> bool:
    # Return stair keep corridor.
    stair_n = len(RETURN_STAIR_PROFILE)
    stair_x0 = RETURN_STAIR_CENTER_X - 0.5 * (stair_n - 1) * RETURN_STAIR_DEPTH
    stair_x_min = stair_x0 - 0.5 * RETURN_STAIR_DEPTH
    stair_x_max = stair_x0 + (stair_n - 1) * RETURN_STAIR_DEPTH + 0.5 * RETURN_STAIR_DEPTH
    stair_r = 0.5 * RETURN_STAIR_W + 0.80 + padding
    if _point_to_segment_dist(x, y, stair_x_min, RETURN_STAIR_CENTER_Y, stair_x_max, RETURN_STAIR_CENTER_Y) <= stair_r:
        return True

    # Grade keep area: centered square stack around wp6.
    dx = x - GRADE_WP6[0]
    dy = y - GRADE_WP6[1]
    gx = dx * GRADE_E5[0] + dy * GRADE_E5[1]
    gy = dx * GRADE_E7[0] + dy * GRADE_E7[1]
    if abs(gx) <= (GRADE_HALF_LEN + padding) and abs(gy) <= (GRADE_HALF_LEN + padding):
        return True

    # Route ramp corridors.
    ramp_r = 0.5 * RAMP_WIDTH + 0.90 + padding
    if _point_to_segment_dist(x, y, RAMP_WP7[0], RAMP_WP7[1], RAMP_WP8[0], RAMP_WP8[1]) <= ramp_r:
        return True
    if _point_to_segment_dist(x, y, RAMP_WP8[0], RAMP_WP8[1], RAMP_WP9[0], RAMP_WP9[1]) <= ramp_r:
        return True
    if _point_to_segment_dist(x, y, RAMP_WP9[0], RAMP_WP9[1], RAMP_WP10[0], RAMP_WP10[1]) <= ramp_r:
        return True
    return False


def _rect_overlaps_clear_zone(tx: float, ty: float, hx: float, hy: float, padding: float = 0.0) -> bool:
    """Rectangle-circle overlap in XY for forbidden zones."""
    # Conservative rectangle-vs-corridor check by inflating with half diagonal.
    rect_r = (hx * hx + hy * hy) ** 0.5
    if _in_terrain_keep_corridor(tx, ty, padding + rect_r):
        return True
    for cx, cy, rr in ALL_KEEP_ZONES:
        r = rr + padding
        dx = max(abs(cx - tx) - hx, 0.0)
        dy = max(abs(cy - ty) - hy, 0.0)
        if dx * dx + dy * dy <= r * r:
            return True
    return False


def xform_box(
    name: str,
    tx: float,
    ty: float,
    tz: float,
    sx: float,
    sy: float,
    sz: float,
    color: tuple[float, float, float],
    collider: bool = True,
    respect_clear_zones: bool = False,
    clear_padding: float = 0.0,
    yaw_deg: float = 0.0,
    rotate_xyz_deg: tuple[float, float, float] | None = None,
) -> str:
    if collider and respect_clear_zones:
        if _rect_overlaps_clear_zone(tx, ty, 0.5 * sx, 0.5 * sy, clear_padding):
            return ""
    collider_header = ""
    collider_line = ""
    if collider:
        collider_header = ' (\n            prepend apiSchemas = ["PhysicsCollisionAPI"]\n        )'
        collider_line = "            bool physics:collisionEnabled = 1\n"
    if rotate_xyz_deg is not None:
        rx, ry, rz = rotate_xyz_deg
        rotate_line = f"        float3 xformOp:rotateXYZ = ({rx}, {ry}, {rz})\n"
        op_order = '["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]'
    elif abs(yaw_deg) > 1.0e-6:
        rotate_line = f"        float3 xformOp:rotateXYZ = (0, 0, {yaw_deg})\n"
        op_order = '["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]'
    else:
        rotate_line = ""
        op_order = '["xformOp:translate", "xformOp:scale"]'
    return f'''    def Xform "{name}"
    {{
        float3 xformOp:translate = ({tx}, {ty}, {tz})
{rotate_line}        float3 xformOp:scale = ({sx}, {sy}, {sz})
        uniform token[] xformOpOrder = {op_order}

        def Cube "geom"{collider_header}
        {{
            double size = 1
{collider_line}            color3f[] primvars:displayColor = [({color[0]}, {color[1]}, {color[2]})]
            uniform token primvars:displayColor:interpolation = "constant"
        }}
    }}\n'''


def xform_cylinder(
    name: str,
    tx: float,
    ty: float,
    tz: float,
    radius: float,
    height: float,
    axis: str,
    color: tuple[float, float, float],
    collider: bool = True,
    respect_clear_zones: bool = False,
    clear_padding: float = 0.0,
) -> str:
    if collider and respect_clear_zones:
        axis_u = axis.upper()
        if axis_u == "X":
            hx, hy = 0.5 * height, radius
        elif axis_u == "Y":
            hx, hy = radius, 0.5 * height
        else:
            hx = hy = radius
        if _rect_overlaps_clear_zone(tx, ty, hx, hy, clear_padding):
            return ""
    collider_header = ""
    collider_line = ""
    if collider:
        collider_header = ' (\n            prepend apiSchemas = ["PhysicsCollisionAPI"]\n        )'
        collider_line = "            bool physics:collisionEnabled = 1\n"
    return f'''    def Xform "{name}"
    {{
        float3 xformOp:translate = ({tx}, {ty}, {tz})
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cylinder "geom"{collider_header}
        {{
            double radius = {radius}
            double height = {height}
            token axis = "{axis}"
{collider_line}            color3f[] primvars:displayColor = [({color[0]}, {color[1]}, {color[2]})]
            uniform token primvars:displayColor:interpolation = "constant"
        }}
    }}\n'''


def in_clear_zone(x: float, y: float, padding: float = 0.0) -> bool:
    if _in_terrain_keep_corridor(x, y, padding):
        return True
    for cx, cy, rr in ALL_KEEP_ZONES:
        if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= (rr + padding) * (rr + padding):
            return True
    return False


def _format_usda_float(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("#usda 1.0\n")
    lines.append("(\n")
    lines.append('    defaultPrim = "World"\n')
    lines.append('    upAxis = "Z"\n')
    lines.append("    metersPerUnit = 1\n")
    lines.append(")\n")
    lines.append('def Xform "World"\n{\n')

    # Hall shell
    hall_x = 104.0
    hall_y = 62.0
    lines.append(xform_box("Ground", 0.0, 0.0, -0.09, hall_x, hall_y, 0.18, COL["floor_main"]))
    lines.append(xform_box("WallNorth", 0.0, 30.5, 3.2, hall_x, 0.6, 6.4, COL["wall_top"]))
    lines.append(xform_box("WallSouth", 0.0, -30.5, 3.2, hall_x, 0.6, 6.4, COL["wall_top"]))
    lines.append(xform_box("WallEast", 51.5, 0.0, 3.2, 0.6, hall_y, 6.4, COL["wall_top"]))
    lines.append(xform_box("WallWest", -51.5, 0.0, 3.2, 0.6, hall_y, 6.4, COL["wall_top"]))
    lines.append(xform_box("WallNorthBase", 0.0, 30.1, 1.1, hall_x, 0.2, 2.2, COL["wall_base"], collider=False))
    lines.append(xform_box("WallSouthBase", 0.0, -30.1, 1.1, hall_x, 0.2, 2.2, COL["wall_base"], collider=False))

    # Floor coatings and painted routes (visual only)
    lines.append(xform_box("FloorLaneMain", 0.0, 0.0, 0.003, 96.0, 4.0, 0.006, COL["floor_lane"], collider=False))
    lines.append(xform_box("FloorLaneNorth", 0.0, 10.0, 0.003, 96.0, 2.6, 0.006, COL["floor_lane"], collider=False))
    lines.append(xform_box("FloorLaneSouth", 0.0, -10.0, 0.003, 96.0, 2.6, 0.006, COL["floor_lane"], collider=False))
    lines.append(xform_box("LoadingPadWest", -43.0, 0.0, 0.004, 10.0, 16.0, 0.008, COL["floor_loading"], collider=False))
    lines.append(xform_box("LoadingPadEast", 43.0, 0.0, 0.004, 10.0, 16.0, 0.008, COL["floor_loading"], collider=False))

    stripe_idx = 0
    for x in range(-46, 47, 6):
        lines.append(
            xform_box(
                f"CenterStripe_{stripe_idx}",
                float(x),
                0.0,
                0.007,
                2.4,
                0.14,
                0.008,
                COL["stripe_yellow"],
                collider=False,
            )
        )
        stripe_idx += 1
    for y in (-10.0, 10.0):
        for x in range(-46, 47, 8):
            lines.append(
                xform_box(
                    f"EdgeStripe_{stripe_idx}",
                    float(x),
                    y,
                    0.007,
                    1.8,
                    0.1,
                    0.008,
                    COL["stripe_white"],
                    collider=False,
                )
            )
            stripe_idx += 1

    # Columns
    col_idx = 0
    for x in range(-40, 41, 12):
        for y in (-22.0, 22.0):
            lines.append(xform_box(f"Column_{col_idx}", float(x), y, 2.8, 1.2, 1.2, 5.6, COL["steel_dark"]))
            col_idx += 1

    # Inner operation boundary: make the effective driving area smaller and denser.
    lines.append(xform_box("InnerFenceNorth", 0.0, 15.0, 1.2, 72.0, 0.30, 2.4, COL["guard_rail"]))
    lines.append(xform_box("InnerFenceSouth", 0.0, -15.0, 1.2, 72.0, 0.30, 2.4, COL["guard_rail"]))
    lines.append(xform_box("InnerFenceEast", 34.0, 0.0, 1.2, 0.30, 30.0, 2.4, COL["guard_rail"]))
    lines.append(xform_box("InnerFenceWest", -34.0, 0.0, 1.2, 0.30, 30.0, 2.4, COL["guard_rail"]))

    # Cell islands with diverse machine colors.
    machine_colors = [COL["crate_blue"], COL["crate_red"], (0.34, 0.58, 0.33), (0.72, 0.53, 0.22)]
    cell_idx = 0
    for x in (-30.0, -15.0, 0.0, 15.0, 30.0):
        for y in (-13.0, 13.0):
            lines.append(
                xform_box(
                    f"CellBase_{cell_idx}",
                    x,
                    y,
                    0.25,
                    11.0,
                    8.5,
                    0.5,
                    (0.72, 0.72, 0.72),
                    respect_clear_zones=True,
                    clear_padding=0.8,
                )
            )
            lines.append(
                xform_box(
                    f"CellMachine_{cell_idx}",
                    x,
                    y,
                    1.25,
                    7.8,
                    4.8,
                    2.5,
                    machine_colors[cell_idx % len(machine_colors)],
                    respect_clear_zones=True,
                    clear_padding=0.8,
                )
            )
            lines.append(
                xform_box(
                    f"CellGuardFront_{cell_idx}",
                    x,
                    y + 4.0,
                    0.55,
                    8.2,
                    0.25,
                    1.1,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.8,
                )
            )
            lines.append(
                xform_box(
                    f"CellGuardBack_{cell_idx}",
                    x,
                    y - 4.0,
                    0.55,
                    8.2,
                    0.25,
                    1.1,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.8,
                )
            )
            cell_idx += 1

    # Rack aisles and pallet obstacles (kept off the center corridor).
    rack_idx = 0
    for x in (-36.0, -26.0, -16.0, -6.0, 6.0, 16.0, 26.0, 36.0):
        for y in (-20.0, 20.0):
            lines.append(xform_box(f"RackFrame_{rack_idx}", x, y, 2.1, 6.2, 2.0, 4.2, COL["steel_mid"], respect_clear_zones=True))
            lines.append(
                xform_box(
                    f"RackShelfTop_{rack_idx}",
                    x,
                    y,
                    3.2,
                    6.2,
                    2.2,
                    0.18,
                    (0.58, 0.60, 0.63),
                    respect_clear_zones=True,
                )
            )
            lines.append(
                xform_box(
                    f"RackShelfMid_{rack_idx}",
                    x,
                    y,
                    1.9,
                    6.2,
                    2.2,
                    0.18,
                    (0.58, 0.60, 0.63),
                    respect_clear_zones=True,
                )
            )
            lines.append(
                xform_box(
                    f"PalletStack_{rack_idx}",
                    x,
                    y + (2.7 if y < 0 else -2.7),
                    0.35,
                    1.5,
                    1.2,
                    0.7,
                    COL["pallet"],
                    respect_clear_zones=True,
                    clear_padding=0.5,
                )
            )
            rack_idx += 1

    # Barrel clusters + crate stacks as additional obstacles.
    cluster_idx = 0
    for x, y in [(-40.0, -6.0), (-25.0, 7.0), (-11.0, -8.0), (11.0, 8.0), (25.0, -7.0), (40.0, 6.0)]:
        lines.append(
            xform_cylinder(
                f"BarrelA_{cluster_idx}",
                x,
                y,
                0.45,
                0.35,
                0.9,
                "Z",
                COL["barrel"],
                respect_clear_zones=True,
                clear_padding=0.6,
            )
        )
        lines.append(
            xform_cylinder(
                f"BarrelB_{cluster_idx}",
                x + 0.9,
                y + 0.55,
                0.45,
                0.35,
                0.9,
                "Z",
                COL["barrel"],
                respect_clear_zones=True,
                clear_padding=0.6,
            )
        )
        lines.append(
            xform_box(
                f"Crate_{cluster_idx}",
                x - 1.1,
                y - 0.5,
                0.4,
                1.1,
                1.1,
                0.8,
                COL["crate_red"],
                respect_clear_zones=True,
                clear_padding=0.6,
            )
        )
        cluster_idx += 1

    # Low cable-tray bumps crossing travel lanes (forces local avoidance, still traversable).
    tray_idx = 0
    for x in (-22.0, 0.0, 22.0):
        if in_clear_zone(x, 0.0, padding=2.8):
            continue
        lines.append(
            xform_box(
                f"CableTrayMain_{tray_idx}",
                x,
                0.0,
                0.10,
                2.8,
                4.8,
                0.20,
                COL["steel_dark"],
                respect_clear_zones=True,
            )
        )
        lines.append(
            xform_box(
                f"CableTrayNorth_{tray_idx}",
                x,
                10.0,
                0.10,
                2.4,
                2.8,
                0.20,
                COL["steel_dark"],
                respect_clear_zones=True,
            )
        )
        lines.append(
            xform_box(
                f"CableTraySouth_{tray_idx}",
                x,
                -10.0,
                0.10,
                2.4,
                2.8,
                0.20,
                COL["steel_dark"],
                respect_clear_zones=True,
            )
        )
        tray_idx += 1

    # Central slalom obstacles: make encounters frequent on default route.
    slalom_idx = 0
    for x in (-34.0, -26.0, -18.0, -10.0, -2.0, 2.0, 10.0, 18.0, 26.0, 34.0):
        y = 2.8 if (slalom_idx % 2 == 0) else -2.8
        if in_clear_zone(x, y, padding=3.0):
            slalom_idx += 1
            continue
        lines.append(
            xform_box(
                f"SlalomBase_{slalom_idx}",
                x,
                y,
                0.14,
                2.8,
                3.4,
                0.28,
                (0.45, 0.45, 0.46),
                respect_clear_zones=True,
            )
        )
        lines.append(
            xform_box(
                f"SlalomBlock_{slalom_idx}",
                x,
                y,
                0.85,
                2.1,
                2.8,
                1.7,
                COL["steel_mid"],
                respect_clear_zones=True,
            )
        )
        lines.append(
            xform_cylinder(
                f"SlalomPipe_{slalom_idx}",
                x,
                y + (-1.8 if y > 0 else 1.8),
                0.22,
                0.10,
                2.2,
                "Y",
                COL["pipe_orange"],
                respect_clear_zones=True,
            )
        )
        slalom_idx += 1

    # Narrow center blockers (alternating bypass left/right), keeps route interesting.
    for i, x in enumerate((-30.0, -15.0, 0.0, 15.0, 30.0)):
        y = -0.6 if (i % 2 == 0) else 0.6
        if in_clear_zone(x, y, padding=3.2):
            continue
        lines.append(
            xform_box(
                f"CenterBlocker_{i}",
                x,
                y,
                0.55,
                1.2,
                6.0,
                1.1,
                COL["guard_rail"],
                respect_clear_zones=True,
            )
        )

    # Patrol-route complexity pack: add more mid-route wall slits and clutter islands.
    # These are intentionally placed around the default patrol path but keep spawn/goal zones clear.
    corridor_idx = 0
    for x, y, sx, sy in [
        (-21.0, 7.4, 3.8, 0.55),
        (-9.0, 8.2, 3.6, 0.55),
        (4.0, 8.0, 3.6, 0.55),
        (16.0, 7.3, 3.6, 0.55),
        (23.0, -4.8, 0.55, 3.6),
        (12.0, -8.4, 3.8, 0.55),
        (-1.0, -8.9, 3.8, 0.55),
        (-14.5, -8.1, 3.6, 0.55),
        (-22.0, -5.6, 0.55, 3.4),
    ]:
        lines.append(
            xform_box(
                f"PatrolWall_{corridor_idx}",
                x,
                y,
                0.72,
                sx,
                sy,
                1.45,
                COL["steel_dark"],
                respect_clear_zones=True,
                clear_padding=0.9,
            )
        )
        corridor_idx += 1

    clutter_idx = 0
    for x, y in [
        (-24.0, 5.8),
        (-17.0, 8.9),
        (-3.0, 8.7),
        (10.0, 8.3),
        (19.0, 6.9),
        (24.0, -3.9),
        (16.0, -8.7),
        (2.0, -9.1),
        (-10.0, -8.9),
        (-19.0, -7.2),
    ]:
        lines.append(
            xform_cylinder(
                f"PatrolBarrelA_{clutter_idx}",
                x,
                y,
                0.42,
                0.30,
                0.84,
                "Z",
                COL["barrel"],
                respect_clear_zones=True,
                clear_padding=0.9,
            )
        )
        lines.append(
            xform_box(
                f"PatrolCrate_{clutter_idx}",
                x + 0.85,
                y - 0.55,
                0.36,
                0.95,
                0.95,
                0.72,
                COL["crate_blue"] if (clutter_idx % 2 == 0) else COL["crate_red"],
                respect_clear_zones=True,
                clear_padding=0.9,
            )
        )
        clutter_idx += 1

    # Slit gates: two short walls with a narrow pass to force local replanning near patrol path.
    gate_idx = 0
    for x, y, axis in [(-12.0, 2.8, "y"), (6.0, 1.6, "y"), (14.0, -6.6, "x")]:
        if axis == "y":
            left = x - 1.9
            right = x + 1.9
            lines.append(
                xform_box(
                    f"PatrolGateL_{gate_idx}",
                    left,
                    y,
                    0.76,
                    1.8,
                    0.55,
                    1.52,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
            lines.append(
                xform_box(
                    f"PatrolGateR_{gate_idx}",
                    right,
                    y,
                    0.76,
                    1.8,
                    0.55,
                    1.52,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
        else:
            bottom = y - 1.8
            top = y + 1.8
            lines.append(
                xform_box(
                    f"PatrolGateB_{gate_idx}",
                    x,
                    bottom,
                    0.76,
                    0.55,
                    1.8,
                    1.52,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
            lines.append(
                xform_box(
                    f"PatrolGateT_{gate_idx}",
                    x,
                    top,
                    0.76,
                    0.55,
                    1.8,
                    1.52,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
        gate_idx += 1

    # Extra density pack: frequent small obstacles near each patrol segment.
    dense_idx = 0
    for x, y, ax, ay in [
        (-25.6, 2.0, 0.7, 0.6),
        (-22.8, 5.6, -0.8, 0.6),
        (-18.6, 7.4, 0.8, 0.5),
        (-13.0, 8.9, -0.9, 0.4),
        (-7.0, 8.9, 0.9, 0.4),
        (-1.0, 8.8, -0.9, 0.5),
        (5.0, 8.8, 0.9, 0.5),
        (10.8, 8.7, -0.9, 0.4),
        (16.8, 8.4, 0.8, 0.5),
        (22.5, 7.2, -0.8, 0.6),
        (25.8, 1.8, 0.8, 0.6),
        (25.0, -3.3, -0.8, 0.6),
        (21.0, -7.0, 0.8, 0.5),
        (15.0, -9.0, -0.9, 0.4),
        (8.6, -9.3, 0.9, 0.4),
        (2.2, -9.4, -0.9, 0.4),
        (-4.2, -9.3, 0.9, 0.4),
        (-10.5, -8.9, -0.9, 0.4),
        (-16.6, -8.3, 0.9, 0.5),
        (-22.5, -7.0, -0.8, 0.5),
        (-26.5, -4.2, 0.7, 0.6),
    ]:
        lines.append(
            xform_box(
                f"DenseBlock_{dense_idx}",
                x + ax,
                y + ay,
                0.52,
                0.95,
                1.35,
                1.05,
                COL["steel_mid"],
                respect_clear_zones=True,
                clear_padding=0.85,
            )
        )
        lines.append(
            xform_cylinder(
                f"DenseBarrel_{dense_idx}",
                x - 0.65 * ax,
                y - 0.65 * ay,
                0.42,
                0.27,
                0.82,
                "Z",
                COL["barrel"],
                respect_clear_zones=True,
                clear_padding=0.85,
            )
        )
        dense_idx += 1

    # Add more narrow pass gates to prove local replanning in many places.
    gate2_idx = 0
    for x, y, gap_axis in [
        (-20.0, 6.6, "x"),
        (-7.8, 9.6, "x"),
        (8.0, 9.5, "x"),
        (22.0, 5.0, "y"),
        (18.0, -8.8, "x"),
        (0.0, -10.1, "x"),
        (-18.0, -7.8, "x"),
        (-25.6, -2.6, "y"),
    ]:
        if gap_axis == "x":
            # Keep a slit along x-direction (left-right pass)
            lines.append(
                xform_box(
                    f"DenseGateU_{gate2_idx}",
                    x,
                    y + 1.35,
                    0.72,
                    2.8,
                    0.48,
                    1.44,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
            lines.append(
                xform_box(
                    f"DenseGateD_{gate2_idx}",
                    x,
                    y - 1.35,
                    0.72,
                    2.8,
                    0.48,
                    1.44,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
        else:
            # Keep a slit along y-direction (front-back pass)
            lines.append(
                xform_box(
                    f"DenseGateL_{gate2_idx}",
                    x - 1.35,
                    y,
                    0.72,
                    0.48,
                    2.8,
                    1.44,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
            lines.append(
                xform_box(
                    f"DenseGateR_{gate2_idx}",
                    x + 1.35,
                    y,
                    0.72,
                    0.48,
                    2.8,
                    1.44,
                    COL["guard_rail"],
                    respect_clear_zones=True,
                    clear_padding=0.9,
                )
            )
        gate2_idx += 1

    # Rough floor pack: micro undulations (few cm), reduced size for smoother traversal.
    rough_idx = 0
    rough_colors = [COL["rough_dark"], COL["rough_light"], COL["rough_mid"]]
    for x in range(-30, 31, 4):
        for y in (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0):
            if in_clear_zone(float(x), float(y), padding=1.0):
                continue
            hh = 0.025 + 0.010 * float((rough_idx % 4))  # 0.025 ~ 0.055 m
            sx = 1.6 + 0.4 * float((rough_idx + 1) % 3)
            sy = 1.5 + 0.4 * float((rough_idx + 2) % 3)
            ox = (-0.45, -0.15, 0.15, 0.45)[rough_idx % 4]
            oy = (0.35, -0.35, 0.20, -0.20)[(rough_idx + 1) % 4]
            lines.append(
                xform_box(
                    f"RoughBump_{rough_idx}",
                    float(x) + ox,
                    float(y) + oy,
                    0.5 * hh - 0.010,  # partially sink into floor to avoid step edges
                    sx,
                    sy,
                    hh,
                    rough_colors[rough_idx % len(rough_colors)],
                    respect_clear_zones=True,
                    clear_padding=0.50,
                )
            )
            rough_idx += 1

    # Last->first return segment terrain: gentle staircase so route must go over steps.
    # This is terrain, not a detour obstacle (planner excludes ReturnStair_*).
    stair_center_x = RETURN_STAIR_CENTER_X
    stair_y = RETURN_STAIR_CENTER_Y
    stair_depth = RETURN_STAIR_DEPTH
    stair_w = RETURN_STAIR_W
    # Match training-like riser height (3 cm).
    stair_h = 0.3
    stair_profile = RETURN_STAIR_PROFILE  # up then down, max 0.20m
    # Collision-friendly shaping:
    # - slightly deeper treads (small overlap between adjacent steps)
    # - slightly more sink into floor to reduce sharp toe catches on riser edges
    stair_depth_collision = stair_depth + 0.08
    stair_sink = 0.012
    stair_x0 = stair_center_x - 0.5 * (len(stair_profile) - 1) * stair_depth
    for i, lv in enumerate(stair_profile):
        h = stair_h * float(lv)
        x = stair_x0 + i * stair_depth
        stair_col = COL["stair_light"] if (i % 2 == 0) else COL["stair_dark"]
        lines.append(
            xform_box(
                f"ReturnStair_{i}",
                x,
                stair_y,
                0.5 * h - stair_sink,
                stair_depth_collision,
                stair_w,
                h,
                stair_col,
                respect_clear_zones=False,
            )
        )
        # Visual edge marker to emphasize each riser/tread boundary.
        lines.append(
            xform_box(
                f"ReturnStairEdgeMark_{i}",
                x - 0.5 * stair_depth + 0.03,
                stair_y,
                max(0.02, h - 0.004),
                0.06,
                stair_w + 0.16,
                0.01,
                (0.98, 0.98, 0.98),
                collider=False,
            )
        )
    lines.append(
        xform_box(
            "ReturnStairGuidePaint",
            stair_x0 + 0.5 * (len(stair_profile) - 1) * stair_depth,
            stair_y,
            0.01,
            len(stair_profile) * stair_depth + 0.8,
            stair_w + 0.8,
            0.02,
            (0.95, 0.85, 0.18),
            collider=False,
        )
    )

    # Route grade terrain:
    # Build one square terrain rooted at wp6.
    # - wp5 edge: uphill toward wp6
    # - wp7 edge: downhill away from wp6
    # Planner still treats this as traversable terrain.
    def _sample_polyline(points: list[tuple[float, float]], ds: float) -> list[tuple[float, float, float]]:
        if len(points) < 2:
            return []
        seg_lens: list[float] = []
        total = 0.0
        for i in range(len(points) - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            ll = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            seg_lens.append(ll)
            total += ll
        if total <= 1.0e-6:
            return []
        n = max(2, int(total / max(0.4, ds)) + 1)
        out: list[tuple[float, float, float]] = []
        for k in range(n):
            d = (float(k) / float(n - 1)) * total
            acc = 0.0
            seg_i = 0
            while seg_i < len(seg_lens) - 1 and d > acc + seg_lens[seg_i]:
                acc += seg_lens[seg_i]
                seg_i += 1
            seg_d = d - acc
            seg_l = max(1.0e-6, seg_lens[seg_i])
            t = seg_d / seg_l
            x0, y0 = points[seg_i]
            x1, y1 = points[seg_i + 1]
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            out.append((x, y, d / total))
        return out

    # Concentric square layers centered at wp6:
    # largest bottom square reaches wp5/wp7 directions, then progressively smaller
    # squares stack toward the peak at wp6 (5 layers).
    grade_step_target_h = 0.10  # exact 3 cm riser height
    layer_n = 8
    layer_intervals = layer_n - 1
    outer_side = 1.5 * GRADE_HALF_LEN
    inner_side = 3.6  # enlarge the final (top) square for more stable contact area
    side_step = (outer_side - inner_side) / max(1, (layer_n - 1))
    h_step = grade_step_target_h
    grade_peak_h_effective = GRADE_EDGE_H + h_step * float(layer_intervals)
    # Keep each layer thickness close to per-layer height increment to reduce
    # overlap-induced contact artifacts near the summit.
    grade_layer_h = grade_step_target_h

    for li in range(layer_n):
        side = max(inner_side, outer_side - side_step * float(li))
        h_top = GRADE_EDGE_H + h_step * float(li)
        grade_col = COL["grade_up_a"] if (li % 2 == 0) else COL["grade_up_b"]
        lines.append(
            xform_box(
                f"GradeLayer_{li}",
                GRADE_WP6[0],
                GRADE_WP6[1],
                h_top - 0.5 * grade_layer_h,
                side,
                side,
                grade_layer_h,
                grade_col,
                respect_clear_zones=False,
                yaw_deg=GRADE_YAW_DEG,
            )
        )
        # Bright top-edge ring marker for stronger visual depth cue.
        ring_th = 0.12
        ring_col = (0.98, 0.95, 0.20) if (li % 2 == 0) else (0.08, 0.08, 0.08)
        lines.append(
            xform_box(
                f"GradeEdgeRing_X_{li}",
                GRADE_WP6[0],
                GRADE_WP6[1],
                h_top + 0.003,
                max(0.4, side - ring_th),
                max(0.4, side - ring_th),
                0.006,
                ring_col,
                collider=False,
                yaw_deg=GRADE_YAW_DEG,
            )
        )

    # Route pit terrain:
    # - wp7 -> wp8 : down-stairs into pit
    # - wp8 -> wp9 : flat pit floor
    # - wp9 -> wp10: up-stairs out of pit
    # This mimics train-side pit/stairs behavior better than long ramps.
    def _add_route_stair_segment(
        name_prefix: str,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        z_start: float,
        z_end: float,
        color_a: tuple[float, float, float],
        color_b: tuple[float, float, float],
    ) -> None:
        vx = bx - ax
        vy = by - ay
        seg_len = (vx * vx + vy * vy) ** 0.5
        if seg_len <= 1.0e-6:
            return
        ux = vx / seg_len
        uy = vy / seg_len
        dz = z_end - z_start
        n_steps = max(1, int(round(abs(dz) / max(1.0e-6, ROUTE_PIT_STEP_H))))
        step_h = abs(dz) / float(n_steps)
        tread_len = seg_len / float(n_steps)
        yaw_deg = math.degrees(math.atan2(vy, vx))
        for i in range(n_steps):
            t0 = float(i) / float(n_steps)
            t1 = float(i + 1) / float(n_steps)
            xm = ax + ux * seg_len * (0.5 * (t0 + t1))
            ym = ay + uy * seg_len * (0.5 * (t0 + t1))
            z_top = z_start + dz * t1
            col = color_a if (i % 2 == 0) else color_b
            lines.append(
                xform_box(
                    f"{name_prefix}_{i}",
                    xm,
                    ym,
                    z_top - 0.5 * step_h - ROUTE_PIT_STEP_SINK,
                    tread_len + ROUTE_PIT_STEP_OVERLAP,
                    RAMP_WIDTH,
                    step_h,
                    col,
                    respect_clear_zones=False,
                    yaw_deg=yaw_deg,
                )
            )

    _add_route_stair_segment(
        "RoutePitDown_7_8",
        RAMP_WP7[0],
        RAMP_WP7[1],
        RAMP_WP8[0],
        RAMP_WP8[1],
        0.0,
        -ROUTE_PIT_DEPTH,
        COL["grade_down_a"],
        COL["grade_down_b"],
    )
    _add_route_stair_segment(
        "RoutePitUp_9_10",
        RAMP_WP9[0],
        RAMP_WP9[1],
        RAMP_WP10[0],
        RAMP_WP10[1],
        -ROUTE_PIT_DEPTH,
        0.0,
        COL["grade_up_a"],
        COL["grade_up_b"],
    )
    # Pit floor across wp8 -> wp9.
    def _add_route_floor(
        name: str,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        z_top: float,
        color: tuple[float, float, float],
    ) -> None:
        vx = bx - ax
        vy = by - ay
        seg_len = (vx * vx + vy * vy) ** 0.5
        if seg_len <= 1.0e-6:
            return
        yaw_deg = math.degrees(math.atan2(vy, vx))
        cx = 0.5 * (ax + bx)
        cy = 0.5 * (ay + by)
        body_th = max(0.04, RAMP_BODY_THICKNESS)
        lines.append(
            xform_box(
                name,
                cx,
                cy,
                z_top - 0.5 * body_th,
                seg_len + 0.10,
                RAMP_WIDTH,
                body_th,
                color,
                respect_clear_zones=False,
                yaw_deg=yaw_deg,
            )
        )

    _add_route_floor(
        "RoutePitFloor_8_9",
        RAMP_WP8[0],
        RAMP_WP8[1],
        RAMP_WP9[0],
        RAMP_WP9[1],
        -ROUTE_PIT_DEPTH,
        COL["steel_mid"],
    )

    # Height-scan proxy mesh (single Mesh prim for RayCaster input).
    # Includes a large flat base + return stair treads + grade top layers.
    mesh_points: list[tuple[float, float, float]] = []
    mesh_face_counts: list[int] = []
    mesh_face_indices: list[int] = []

    def _add_top_quad(cx: float, cy: float, sx: float, sy: float, z: float, yaw_deg: float = 0.0) -> None:
        hx = 0.5 * sx
        hy = 0.5 * sy
        local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        if abs(yaw_deg) > 1.0e-9:
            th = math.radians(yaw_deg)
            ct = math.cos(th)
            st = math.sin(th)
            corners = [(cx + ct * lx - st * ly, cy + st * lx + ct * ly) for (lx, ly) in local]
        else:
            corners = [(cx + lx, cy + ly) for (lx, ly) in local]
        base = len(mesh_points)
        mesh_points.extend([(corners[0][0], corners[0][1], z), (corners[1][0], corners[1][1], z), (corners[2][0], corners[2][1], z), (corners[3][0], corners[3][1], z)])
        mesh_face_counts.append(4)
        mesh_face_indices.extend([base, base + 1, base + 2, base + 3])

    # Large flat base.
    _add_top_quad(0.0, 0.0, hall_x, hall_y, 0.0)

    # Return stair top surfaces.
    for i, lv in enumerate(stair_profile):
        h = stair_h * float(lv)
        x = stair_x0 + i * stair_depth
        z_top = h - stair_sink
        _add_top_quad(x, stair_y, stair_depth_collision, stair_w, z_top)

    # Grade layer top surfaces.
    for li in range(layer_n):
        side = max(inner_side, outer_side - side_step * float(li))
        h_top = GRADE_EDGE_H + h_step * float(li)
        _add_top_quad(GRADE_WP6[0], GRADE_WP6[1], side, side, h_top, yaw_deg=GRADE_YAW_DEG)

    # Route pit top surfaces for height scanner.
    def _add_route_stair_tops(
        ax: float,
        ay: float,
        bx: float,
        by: float,
        z_start: float,
        z_end: float,
    ) -> None:
        vx = bx - ax
        vy = by - ay
        seg_len = (vx * vx + vy * vy) ** 0.5
        if seg_len <= 1.0e-6:
            return
        ux = vx / seg_len
        uy = vy / seg_len
        dz = z_end - z_start
        n_steps = max(1, int(round(abs(dz) / max(1.0e-6, ROUTE_PIT_STEP_H))))
        tread_len = seg_len / float(n_steps)
        for i in range(n_steps):
            t0 = float(i) / float(n_steps)
            t1 = float(i + 1) / float(n_steps)
            xm = ax + ux * seg_len * (0.5 * (t0 + t1))
            ym = ay + uy * seg_len * (0.5 * (t0 + t1))
            z_top = z_start + dz * t1 - ROUTE_PIT_STEP_SINK
            _add_top_quad(xm, ym, tread_len + ROUTE_PIT_STEP_OVERLAP, RAMP_WIDTH, z_top, yaw_deg=math.degrees(math.atan2(vy, vx)))

    _add_route_stair_tops(RAMP_WP7[0], RAMP_WP7[1], RAMP_WP8[0], RAMP_WP8[1], 0.0, -ROUTE_PIT_DEPTH)
    _add_top_quad(
        0.5 * (RAMP_WP8[0] + RAMP_WP9[0]),
        0.5 * (RAMP_WP8[1] + RAMP_WP9[1]),
        ((RAMP_WP9[0] - RAMP_WP8[0]) ** 2 + (RAMP_WP9[1] - RAMP_WP8[1]) ** 2) ** 0.5 + 0.10,
        RAMP_WIDTH,
        -ROUTE_PIT_DEPTH,
        yaw_deg=math.degrees(math.atan2(RAMP_WP9[1] - RAMP_WP8[1], RAMP_WP9[0] - RAMP_WP8[0])),
    )
    _add_route_stair_tops(RAMP_WP9[0], RAMP_WP9[1], RAMP_WP10[0], RAMP_WP10[1], -ROUTE_PIT_DEPTH, 0.0)

    points_s = ", ".join(f"({_format_usda_float(px)}, {_format_usda_float(py)}, {_format_usda_float(pz)})" for px, py, pz in mesh_points)
    counts_s = ", ".join(str(c) for c in mesh_face_counts)
    indices_s = ", ".join(str(i) for i in mesh_face_indices)
    lines.append(
        '    def Mesh "HeightScanMesh"\n'
        "    {\n"
        f"        point3f[] points = [{points_s}]\n"
        f"        int[] faceVertexCounts = [{counts_s}]\n"
        f"        int[] faceVertexIndices = [{indices_s}]\n"
        '        uniform token subdivisionScheme = "none"\n'
        '        uniform token visibility = "invisible"\n'
        "    }\n"
    )

    # Upper/lower lane clutter to increase encounter frequency in long patrol stretches.
    mega_idx = 0
    for x, y in [
        (-23.0, 10.8),
        (-18.0, 11.2),
        (-10.0, 11.0),
        (-1.0, 10.9),
        (7.0, 10.7),
        (15.0, 10.4),
        (22.0, 9.8),
        (20.0, -11.0),
        (12.0, -11.2),
        (4.0, -11.3),
        (-4.0, -11.2),
        (-12.0, -11.0),
        (-20.0, -10.4),
    ]:
        lines.append(
            xform_box(
                f"MegaBlock_{mega_idx}",
                x,
                y,
                0.66,
                1.7,
                1.1,
                1.32,
                COL["steel_dark"],
                respect_clear_zones=True,
                clear_padding=0.55,
            )
        )
        lines.append(
            xform_cylinder(
                f"MegaPipe_{mega_idx}",
                x + 1.15,
                y - 0.75,
                0.18,
                0.11,
                2.0,
                "Y",
                COL["pipe_orange"],
                respect_clear_zones=True,
                clear_padding=0.55,
            )
        )
        lines.append(
            xform_cylinder(
                f"MegaBarrel_{mega_idx}",
                x - 1.0,
                y + 0.65,
                0.40,
                0.26,
                0.80,
                "Z",
                COL["barrel"],
                respect_clear_zones=True,
                clear_padding=0.55,
            )
        )
        mega_idx += 1

    # Pipe network: orange process pipes + blue/green utility pipes.
    main_pipe_ys = (-17.0, -8.0, 8.0, 17.0)
    for i, y in enumerate(main_pipe_ys):
        lines.append(
            xform_cylinder(
                f"FloorPipeOrange_{i}",
                0.0,
                y,
                0.22,
                radius=0.12,
                height=86.0,
                axis="X",
                color=COL["pipe_orange"],
                respect_clear_zones=True,
            )
        )
    for i, x in enumerate((-32.0, -14.0, 14.0, 32.0)):
        lines.append(
            xform_cylinder(
                f"BranchPipeOrange_{i}",
                x,
                -13.0,
                0.22,
                radius=0.10,
                height=10.0,
                axis="Y",
                color=COL["pipe_orange"],
                respect_clear_zones=True,
            )
        )
        lines.append(
            xform_cylinder(
                f"BranchPipeOrangeTop_{i}",
                x,
                13.0,
                0.22,
                radius=0.10,
                height=10.0,
                axis="Y",
                color=COL["pipe_orange"],
                respect_clear_zones=True,
            )
        )

    for i, z in enumerate((1.4, 2.3, 3.2)):
        lines.append(xform_cylinder(f"WallPipeBlueN_{i}", 0.0, 29.2, z, radius=0.10, height=92.0, axis="X", color=COL["pipe_blue"]))
        lines.append(xform_cylinder(f"WallPipeBlueS_{i}", 0.0, -29.2, z, radius=0.10, height=92.0, axis="X", color=COL["pipe_blue"]))
    for i, x in enumerate((-34.0, -17.0, 0.0, 17.0, 34.0)):
        lines.append(xform_cylinder(f"RiserGreenN_{i}", x, 28.6, 2.0, radius=0.11, height=3.4, axis="Z", color=COL["pipe_green"]))
        lines.append(xform_cylinder(f"RiserGreenS_{i}", x, -28.6, 2.0, radius=0.11, height=3.4, axis="Z", color=COL["pipe_green"]))

    # Safety bollards around loading areas.
    bollard_idx = 0
    for x in (-44.0, -41.0, -38.0, 38.0, 41.0, 44.0):
        for y in (-8.0, 8.0):
            lines.append(
                xform_cylinder(
                    f"Bollard_{bollard_idx}",
                    x,
                    y,
                    0.45,
                    0.15,
                    0.9,
                    "Z",
                    COL["guard_rail"],
                    respect_clear_zones=True,
                )
            )
            bollard_idx += 1

    # Spawn / multi-goal markers (visual only).
    lines.append(xform_cylinder("SpawnMarker", SPAWN_POINT[0], SPAWN_POINT[1], 0.03, 0.28, 0.06, "Z", (0.20, 0.85, 0.20), collider=False))
    for gi, (gx, gy) in enumerate(GOAL_POINTS):
        is_grade_peak_goal = (abs(gx - GRADE_WP6[0]) <= 1.0e-6) and (abs(gy - GRADE_WP6[1]) <= 1.0e-6)
        is_ramp_top_goal = False
        if is_grade_peak_goal:
            goal_marker_z = grade_peak_h_effective + 0.07
            goal_xform_z = grade_peak_h_effective + 0.28
        elif is_ramp_top_goal:
            goal_marker_z = RAMP_PEAK_H + 0.07
            goal_xform_z = RAMP_PEAK_H + 0.28
        else:
            goal_marker_z = 0.03
            goal_xform_z = 0.25
        lines.append(xform_cylinder(f"GoalMarker_{gi}", gx, gy, goal_marker_z, 0.24, 0.06, "Z", (0.15, 0.60, 0.95), collider=False))
        lines.append(
            f'    def Xform "Goal_{gi}"\n'
            "    {\n"
            f'        float3 xformOp:translate = ({gx}, {gy}, {goal_xform_z})\n'
            '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
            "    }\n"
        )

    # Backward-compatible single Goal prim -> first goal point.
    lines.append(
        '    def Xform "Spawn"\n'
        "    {\n"
        f'        float3 xformOp:translate = ({SPAWN_POINT[0]}, {SPAWN_POINT[1]}, 0.25)\n'
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "    }\n"
    )
    lines.append(
        '    def Xform "Goal"\n'
        "    {\n"
        f'        float3 xformOp:translate = ({GOAL_POINTS[0][0]}, {GOAL_POINTS[0][1]}, '
        f'{(grade_peak_h_effective + 0.28) if ((abs(GOAL_POINTS[0][0] - GRADE_WP6[0]) <= 1.0e-6) and (abs(GOAL_POINTS[0][1] - GRADE_WP6[1]) <= 1.0e-6)) else 0.25})\n'
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "    }\n"
    )

    lines.append("}\n")
    OUTPUT.write_text("".join(lines), encoding="utf-8")
    print(f"[OK] Generated: {OUTPUT}")
    print(
        f"[INFO] Industrial map v32 generated (height-scan mesh + 3cm risers, grade peak={grade_peak_h_effective:.3f}m, route-pit depth={ROUTE_PIT_DEPTH:.3f}m)."
    )


if __name__ == "__main__":
    main()
