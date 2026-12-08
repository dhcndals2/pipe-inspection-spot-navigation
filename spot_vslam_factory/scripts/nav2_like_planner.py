import heapq
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch


_FLOAT3_RE = re.compile(r"\(([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\)")
_SINGLE_RE = re.compile(r"=\s*([-+0-9.eE]+)")
_XFORM_NAME_RE = re.compile(r'^def\s+Xform\s+"([^"]+)"')
_TRAVERSABLE_TERRAIN_PREFIXES = (
    "RoughBump_",
    "RoughPatch_",
    "ReturnRough_",
    "ReturnStair_",
    "RouteRampUp_",
    "RouteRampDown_",
    "RouteBridge_",
    "GradeLayer_",
    "W56Grade_",
    "W67Grade_",
    "W678Grade_",
    "RoughUndulation_",
)


class OccupancyGridPlanner:
    """Simple 2D occupancy-grid A* planner with dynamic obstacle TTL."""

    def __init__(self, min_x: float, max_x: float, min_y: float, max_y: float, resolution: float):
        self.resolution = float(max(0.05, resolution))
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.min_y = float(min_y)
        self.max_y = float(max_y)
        self.width = int(math.ceil((self.max_x - self.min_x) / self.resolution)) + 1
        self.height = int(math.ceil((self.max_y - self.min_y) / self.resolution)) + 1

        self.static_occ: set[int] = set()
        self.dynamic_occ_ttl: Dict[int, int] = {}

    def _idx(self, ix: int, iy: int) -> int:
        return iy * self.width + ix

    def _cell(self, idx: int) -> Tuple[int, int]:
        return idx % self.width, idx // self.width

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(round((x - self.min_x) / self.resolution))
        iy = int(round((y - self.min_y) / self.resolution))
        return ix, iy

    def cell_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        x = self.min_x + ix * self.resolution
        y = self.min_y + iy * self.resolution
        return x, y

    def is_blocked(self, ix: int, iy: int) -> bool:
        if not self.in_bounds(ix, iy):
            return True
        idx = self._idx(ix, iy)
        return (idx in self.static_occ) or (idx in self.dynamic_occ_ttl)

    def mark_static_rect(self, cx: float, cy: float, hx: float, hy: float) -> None:
        ix0, iy0 = self.world_to_cell(cx - hx, cy - hy)
        ix1, iy1 = self.world_to_cell(cx + hx, cy + hy)
        for iy in range(max(0, iy0), min(self.height - 1, iy1) + 1):
            for ix in range(max(0, ix0), min(self.width - 1, ix1) + 1):
                self.static_occ.add(self._idx(ix, iy))

    def mark_dynamic_circle(self, cx: float, cy: float, radius: float, ttl_steps: int) -> None:
        ttl = int(max(1, ttl_steps))
        ix0, iy0 = self.world_to_cell(cx - radius, cy - radius)
        ix1, iy1 = self.world_to_cell(cx + radius, cy + radius)
        r2 = radius * radius
        for iy in range(max(0, iy0), min(self.height - 1, iy1) + 1):
            for ix in range(max(0, ix0), min(self.width - 1, ix1) + 1):
                xw, yw = self.cell_to_world(ix, iy)
                if (xw - cx) * (xw - cx) + (yw - cy) * (yw - cy) <= r2:
                    idx = self._idx(ix, iy)
                    self.dynamic_occ_ttl[idx] = max(self.dynamic_occ_ttl.get(idx, 0), ttl)

    def decay_dynamic(self) -> None:
        if not self.dynamic_occ_ttl:
            return
        expired = []
        for idx in list(self.dynamic_occ_ttl.keys()):
            self.dynamic_occ_ttl[idx] -= 1
            if self.dynamic_occ_ttl[idx] <= 0:
                expired.append(idx)
        for idx in expired:
            self.dynamic_occ_ttl.pop(idx, None)

    def _nearest_free(self, ix: int, iy: int, max_radius: int = 12) -> Optional[Tuple[int, int]]:
        if not self.is_blocked(ix, iy):
            return ix, iy
        for r in range(1, max_radius + 1):
            for dy in range(-r, r + 1):
                for dx in (-r, r):
                    nx, ny = ix + dx, iy + dy
                    if self.in_bounds(nx, ny) and not self.is_blocked(nx, ny):
                        return nx, ny
            for dx in range(-r + 1, r):
                for dy in (-r, r):
                    nx, ny = ix + dx, iy + dy
                    if self.in_bounds(nx, ny) and not self.is_blocked(nx, ny):
                        return nx, ny
        return None

    def plan(self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float], max_expansions: int = 250000) -> List[Tuple[float, float]]:
        sx, sy = self.world_to_cell(start_xy[0], start_xy[1])
        gx, gy = self.world_to_cell(goal_xy[0], goal_xy[1])

        s_free = self._nearest_free(sx, sy)
        g_free = self._nearest_free(gx, gy)
        if s_free is None or g_free is None:
            return []
        sx, sy = s_free
        gx, gy = g_free

        start = self._idx(sx, sy)
        goal = self._idx(gx, gy)

        def heuristic(idx: int) -> float:
            ix, iy = self._cell(idx)
            return math.hypot(ix - gx, iy - gy)

        open_heap: List[Tuple[float, float, int]] = []
        heapq.heappush(open_heap, (heuristic(start), 0.0, start))
        g_score: Dict[int, float] = {start: 0.0}
        parent: Dict[int, int] = {}
        visited: set[int] = set()

        best = start
        best_h = heuristic(start)

        nbrs = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (1, 1, math.sqrt(2.0)),
        ]

        expansions = 0
        while open_heap and expansions < max_expansions:
            _, gc, cur = heapq.heappop(open_heap)
            if cur in visited:
                continue
            visited.add(cur)
            expansions += 1

            hcur = heuristic(cur)
            if hcur < best_h:
                best_h = hcur
                best = cur

            if cur == goal:
                best = goal
                break

            cx, cy = self._cell(cur)
            for dx, dy, step_cost in nbrs:
                nx, ny = cx + dx, cy + dy
                if self.is_blocked(nx, ny):
                    continue
                nidx = self._idx(nx, ny)
                ng = gc + step_cost
                if ng >= g_score.get(nidx, float("inf")):
                    continue
                g_score[nidx] = ng
                parent[nidx] = cur
                heapq.heappush(open_heap, (ng + heuristic(nidx), ng, nidx))

        # Reconstruct (goal if reached else best partial)
        path_idx = []
        cur = best
        path_idx.append(cur)
        while cur in parent:
            cur = parent[cur]
            path_idx.append(cur)
            if cur == start:
                break
        path_idx.reverse()

        if len(path_idx) < 2:
            return []

        path = [self.cell_to_world(*self._cell(i)) for i in path_idx]
        return _sparsify_path(path, min_seg=0.55)


def _parse_float3(line: str) -> Optional[Tuple[float, float, float]]:
    m = _FLOAT3_RE.search(line)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def _parse_single(line: str) -> Optional[float]:
    m = _SINGLE_RE.search(line)
    if not m:
        return None
    return float(m.group(1))


def parse_usda_collision_obstacles(path: str) -> List[Tuple[float, float, float, float]]:
    """Parse collider footprints from generated USDA.

    Returns list of (cx, cy, hx, hy) in meters.
    """
    if not os.path.isfile(path) or not path.endswith(".usda"):
        return []

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    obs: List[Tuple[float, float, float, float]] = []
    scope_stack: List[dict] = []
    pending_scope: Optional[dict] = None

    def _push_scope() -> None:
        nonlocal pending_scope
        if pending_scope is not None:
            scope_stack.append(pending_scope)
            pending_scope = None
        else:
            scope_stack.append({"kind": "other"})

    def _nearest_scope(kind: str) -> Optional[dict]:
        for sc in reversed(scope_stack):
            if sc.get("kind") == kind:
                return sc
        return None

    def _emit_geom(geom_sc: dict) -> None:
        if not geom_sc.get("collision", False):
            return
        xform_sc = _nearest_scope("xform")
        if xform_sc is None:
            return
        xform_name = str(xform_sc.get("name", ""))
        if any(xform_name.startswith(pfx) for pfx in _TRAVERSABLE_TERRAIN_PREFIXES):
            # Keep physical collision for locomotion, but don't treat terrain undulations as
            # nav obstacles that require detours.
            return
        tx, ty, tz = xform_sc.get("translate", (0.0, 0.0, 0.0))
        sx, sy, sz = xform_sc.get("scale", (1.0, 1.0, 1.0))

        gtype = geom_sc.get("geom")
        if gtype == "cube":
            size = float(geom_sc.get("size", 1.0))
            hx = 0.5 * abs(sx) * size
            hy = 0.5 * abs(sy) * size
            hz = 0.5 * abs(sz) * size
            # Ignore large, near-flat floor plates.
            if hz < 0.20 and (hx * hy) > 30.0 and abs(float(tz)) < 0.30:
                return
            if hx > 0.0 and hy > 0.0:
                obs.append((float(tx), float(ty), float(hx), float(hy)))
        elif gtype == "cylinder":
            r = float(geom_sc.get("radius") or 0.0)
            h = float(geom_sc.get("height") or 0.0)
            axis = str(geom_sc.get("axis", "Z")).upper()
            if axis == "X":
                hx, hy = 0.5 * h, r
            elif axis == "Y":
                hx, hy = r, 0.5 * h
            else:
                hx = hy = r
            hx = abs(float(hx))
            hy = abs(float(hy))
            hz = 0.5 * abs(float(h))
            if hz < 0.10 and (hx * hy) > 20.0 and abs(float(tz)) < 0.30:
                return
            if hx > 0.0 and hy > 0.0:
                obs.append((float(tx), float(ty), hx, hy))

    for raw in lines:
        s = raw.strip()

        if s.startswith('def Xform "'):
            m = _XFORM_NAME_RE.match(s)
            xname = m.group(1) if m is not None else ""
            pending_scope = {
                "kind": "xform",
                "name": xname,
                "translate": (0.0, 0.0, 0.0),
                "scale": (1.0, 1.0, 1.0),
            }
        elif s.startswith('def Cube "geom"'):
            pending_scope = {
                "kind": "geom",
                "geom": "cube",
                "size": 1.0,
                "collision": False,
            }
        elif s.startswith('def Cylinder "geom"'):
            pending_scope = {
                "kind": "geom",
                "geom": "cylinder",
                "radius": None,
                "height": None,
                "axis": "Z",
                "collision": False,
            }

        # Apply property lines to nearest matching scope.
        if "xformOp:translate" in s:
            p = _parse_float3(s)
            if p is not None:
                xs = _nearest_scope("xform")
                if xs is not None:
                    xs["translate"] = p
        elif "xformOp:scale" in s:
            p = _parse_float3(s)
            if p is not None:
                xs = _nearest_scope("xform")
                if xs is not None:
                    xs["scale"] = p
        elif s.startswith("double size"):
            v = _parse_single(s)
            if v is not None:
                gs = _nearest_scope("geom")
                if gs is not None:
                    gs["size"] = float(v)
        elif s.startswith("double radius"):
            v = _parse_single(s)
            if v is not None:
                gs = _nearest_scope("geom")
                if gs is not None:
                    gs["radius"] = float(v)
        elif s.startswith("double height"):
            v = _parse_single(s)
            if v is not None:
                gs = _nearest_scope("geom")
                if gs is not None:
                    gs["height"] = float(v)
        elif s.startswith("token axis"):
            if '"' in s:
                try:
                    axis = s.split('"')[1].strip().upper()
                except Exception:
                    axis = "Z"
                gs = _nearest_scope("geom")
                if gs is not None:
                    gs["axis"] = axis
        elif "physics:collisionEnabled = 1" in s:
            gs = _nearest_scope("geom")
            if gs is not None:
                gs["collision"] = True

        open_n = raw.count("{")
        close_n = raw.count("}")

        for _ in range(open_n):
            _push_scope()
        for _ in range(close_n):
            if not scope_stack:
                break
            popped = scope_stack.pop()
            if popped.get("kind") == "geom":
                _emit_geom(popped)

    return obs


def build_planner_from_usda(
    usd_path: str,
    waypoints: Sequence[Tuple[float, float]],
    resolution: float,
    inflation: float,
    padding: float,
) -> Tuple[OccupancyGridPlanner, int]:
    obs = parse_usda_collision_obstacles(usd_path)

    xs = [p[0] for p in waypoints] if waypoints else [0.0]
    ys = [p[1] for p in waypoints] if waypoints else [0.0]

    for cx, cy, hx, hy in obs:
        xs.extend([cx - hx, cx + hx])
        ys.extend([cy - hy, cy + hy])

    min_x = min(xs) - float(padding)
    max_x = max(xs) + float(padding)
    min_y = min(ys) - float(padding)
    max_y = max(ys) + float(padding)

    planner = OccupancyGridPlanner(min_x, max_x, min_y, max_y, resolution)
    inflate = float(max(0.0, inflation))
    for cx, cy, hx, hy in obs:
        planner.mark_static_rect(cx, cy, hx + inflate, hy + inflate)
    return planner, len(obs)


def _sparsify_path(path: Sequence[Tuple[float, float]], min_seg: float = 0.5) -> List[Tuple[float, float]]:
    if not path:
        return []
    out = [path[0]]
    last = path[0]
    for p in path[1:-1]:
        if math.hypot(p[0] - last[0], p[1] - last[1]) >= min_seg:
            out.append(p)
            last = p
    if len(path) > 1:
        out.append(path[-1])
    return out


def path_lookahead_target(
    path: Sequence[Tuple[float, float]],
    pos_xy: Tuple[float, float],
    lookahead: float,
) -> Optional[Tuple[float, float]]:
    if not path:
        return None
    if len(path) == 1:
        return path[0]

    # Nearest path index
    best_i = 0
    best_d = float("inf")
    px, py = pos_xy
    for i, (x, y) in enumerate(path):
        d = (x - px) * (x - px) + (y - py) * (y - py)
        if d < best_d:
            best_d = d
            best_i = i

    rem = float(max(0.1, lookahead))
    for i in range(best_i, len(path) - 1):
        x0, y0 = path[i]
        x1, y1 = path[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1.0e-6:
            continue
        if seg >= rem:
            t = rem / seg
            return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
        rem -= seg
    return path[-1]


def inject_dynamic_obstacles_from_depth(
    planner: OccupancyGridPlanner,
    depth: torch.Tensor,
    pos_xy: Tuple[float, float],
    yaw: float,
    hfov_deg: float,
    max_depth: float,
    ttl_steps: int,
    obstacle_radius: float,
    samples: int = 13,
) -> int:
    if depth is None:
        return 0
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or depth.shape[0] < 1:
        return 0

    d0 = depth[0]
    d0 = torch.nan_to_num(d0, nan=max_depth, posinf=max_depth, neginf=0.0)
    d0 = torch.clamp(d0, 0.0, max_depth)

    h, w = d0.shape[0], d0.shape[1]
    r0, r1 = int(0.60 * h), int(0.98 * h)
    if r1 <= r0:
        return 0

    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    px, py = float(pos_xy[0]), float(pos_xy[1])
    hfov = math.radians(max(10.0, min(170.0, hfov_deg)))

    inserted = 0
    n = max(5, samples)
    for i in range(n):
        c = int(round(i * (w - 1) / max(1, (n - 1))))
        c0 = max(0, c - 1)
        c1 = min(w, c + 2)
        patch = d0[r0:r1, c0:c1].reshape(-1)
        valid = patch[(patch > 0.20) & (patch < max_depth)]
        if valid.numel() < 6:
            continue
        # Slightly conservative distance estimate to capture thin obstacles.
        dist = float(torch.quantile(valid, 0.15).item())
        if dist < 0.25 or dist >= max_depth:
            continue

        cn = (2.0 * c / max(1, w - 1)) - 1.0
        bearing = 0.5 * hfov * cn
        xr = dist * math.cos(bearing)
        yr = dist * math.sin(bearing)

        if xr < 0.25:
            continue

        xw = px + cos_y * xr - sin_y * yr
        yw = py + sin_y * xr + cos_y * yr
        planner.mark_dynamic_circle(xw, yw, obstacle_radius, ttl_steps)
        inserted += 1

    return inserted
