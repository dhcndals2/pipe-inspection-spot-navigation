"""Spot autonomy on factory USD using a single rough policy (height-only).

- Uses rough policy only (no horse mode / no policy switching).
- Supports two high-level control modes:
  - waypoint: follow user waypoints
  - pipe_follow: detect orange pipes and follow them
"""

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FACTORY_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
MODEL_DIR = os.path.join(FACTORY_ROOT, "models")
ROUGH_ROOT = "/workspace/isaaclab/my_work/spot_official_baseline"

for p in (ROUGH_ROOT,):
    if p not in sys.path:
        sys.path.insert(0, p)


parser = argparse.ArgumentParser(description="Spot factory autonomy with single rough policy (no depth observations)")
parser.add_argument("--task", type=str, default="Isaac-Spot-Hybrid-Autonav-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument(
    "--usd",
    type=str,
    default="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda",
    help="Factory USD path",
)

# Model selection (rough-only)
parser.add_argument("--rough_run", type=str, default="", help="run dir under spot_official_baseline/logs/rsl_rl/spot_rough_depth")
parser.add_argument(
    "--rough_ckpt",
    type=str,
    default="latest",
    help="Checkpoint filename in selected run, or 'latest' for newest model_XXXX.pt in latest run.",
)
parser.add_argument("--rough_ckpt_path", type=str, default="", help="Absolute checkpoint path override for rough model")

# High-level mode
parser.add_argument("--control_mode", type=str, default="waypoint", choices=["pipe_follow", "waypoint"])

# Waypoint path (used when --control_mode waypoint)
parser.add_argument(
    "--waypoints",
    type=str,
    default="-26,0;-27,4;-14,9;5,9;21,8.5;28,0;24,-6;14,-10;-5,-10;-21,-8;-27,-5;-26,0",
    help="semicolon-separated x,y list. Example: '-62,0;-20,5;10,5;62,0'",
)
parser.add_argument("--waypoints_file", type=str, default="", help="Optional text file with 'x y' or 'x,y' per line")
parser.add_argument("--goal_tolerance", type=float, default=0.9)
parser.add_argument(
    "--start_wp_index",
    type=int,
    default=1,
    help="1-based waypoint index used as initial spawn/target in waypoint mode.",
)
parser.add_argument(
    "--planner_mode",
    type=str,
    default="nav2_like",
    choices=["legacy", "nav2_like"],
    help="High-level waypoint planner: legacy direct-goal or nav2_like global/local planning.",
)
parser.add_argument("--plan_resolution", type=float, default=0.35, help="Grid resolution for nav2-like planning (m/cell).")
parser.add_argument("--plan_inflation", type=float, default=0.55, help="Static obstacle inflation radius for planning (m).")
parser.add_argument("--plan_padding", type=float, default=4.0, help="Planner map boundary padding around route and obstacles (m).")
parser.add_argument("--plan_replan_steps", type=int, default=15, help="Replan period in control steps for nav2-like mode.")
parser.add_argument("--plan_lookahead", type=float, default=1.4, help="Lookahead distance on planned path (m).")
parser.add_argument("--plan_rotate_only_yaw", type=float, default=0.70, help="Rotate-in-place threshold on yaw error (rad).")
parser.add_argument("--plan_depth_hfov_deg", type=float, default=70.0, help="Approx camera horizontal FoV for depth->obstacle projection.")
parser.add_argument("--plan_dynamic_depth_max", type=float, default=5.0, help="Max depth used for dynamic obstacle insertion (m).")
parser.add_argument("--plan_dynamic_ttl_steps", type=int, default=26, help="TTL steps for depth-derived dynamic obstacle cells.")
parser.add_argument("--plan_dynamic_radius", type=float, default=0.45, help="Radius per depth-derived dynamic obstacle (m).")
parser.add_argument(
    "--waypoint_raw_cmd",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use only planner waypoint command (disable stair/grade/peak/avoid/slew shaping in waypoint mode).",
)
parser.add_argument(
    "--raw_yaw_guard",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="In waypoint_raw_cmd mode, prioritize heading alignment when yaw error is large.",
)
parser.add_argument(
    "--raw_yaw_guard_thresh",
    type=float,
    default=0.75,
    help="Yaw error threshold (rad) to start limiting forward/lateral command in raw mode.",
)
parser.add_argument(
    "--raw_yaw_guard_stop",
    type=float,
    default=1.10,
    help="Yaw error threshold (rad) to force rotate-in-place in raw mode.",
)
parser.add_argument(
    "--raw_yaw_guard_fwd_max",
    type=float,
    default=0.25,
    help="Max forward speed while raw yaw guard is active (m/s).",
)

# Command shaping
parser.add_argument("--max_lin", type=float, default=2.4)
parser.add_argument("--max_lat", type=float, default=0.6)
parser.add_argument("--max_yaw", type=float, default=1.2)
parser.add_argument("--k_lin", type=float, default=1.0)
parser.add_argument("--k_yaw", type=float, default=1.8)
parser.add_argument("--stair_zone_center_x", type=float, default=-32.0, help="Center X of stair-assist zone (m)")
parser.add_argument("--stair_zone_center_y", type=float, default=-0.6, help="Center Y of stair-assist zone (m)")
parser.add_argument("--stair_zone_half_x", type=float, default=4.2, help="Half-width X of stair-assist zone (m)")
parser.add_argument("--stair_zone_half_y", type=float, default=3.8, help="Half-width Y of stair-assist zone (m)")
parser.add_argument("--stair_max_lin", type=float, default=0.45, help="Max forward speed in stair-assist zone (m/s)")
parser.add_argument("--stair_max_lat", type=float, default=0.10, help="Max lateral speed in stair-assist zone (m/s)")
parser.add_argument("--stair_yaw_gate", type=float, default=0.30, help="If |yaw_err| exceeds this in stair zone, rotate-first (rad)")
parser.add_argument("--stair_rotate_yaw", type=float, default=0.75, help="Max yaw rate while rotate-first in stair zone (rad/s)")
parser.add_argument(
    "--stair_motion_constraints",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Apply stair-zone speed/heading clamps. Disable to keep only stair obstacle-relax behavior.",
)
parser.add_argument(
    "--stair_keep_progress",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Keep a minimum forward crawl in stair zone instead of full stop during heading alignment.",
)
parser.add_argument(
    "--stair_progress_min_lin",
    type=float,
    default=0.10,
    help="Minimum forward speed to keep in stair zone when progress mode is enabled (m/s).",
)
parser.add_argument(
    "--stair_near_relax_depth",
    type=float,
    default=0.95,
    help="In stair zone, ignore near-avoid if depth is above this value (m) to reduce stair-geometry false positives.",
)
parser.add_argument(
    "--grade_center_assist",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Force centerline tracking on slope legs (8->9 uphill, 9->10 downhill).",
)
parser.add_argument("--grade_up_start_wp", type=int, default=8, help="1-based waypoint index for uphill leg start.")
parser.add_argument("--grade_peak_wp", type=int, default=9, help="1-based waypoint index for uphill leg end / downhill start.")
parser.add_argument("--grade_down_wp", type=int, default=10, help="1-based waypoint index for downhill leg end.")
parser.add_argument("--grade_max_lin", type=float, default=1.05, help="Max forward speed on grade centerline assist (m/s).")
parser.add_argument("--grade_center_k", type=float, default=0.90, help="Cross-track correction gain on grade legs.")
parser.add_argument("--grade_center_max", type=float, default=0.22, help="Max world-frame centerline correction speed (m/s).")
parser.add_argument(
    "--grade_ledge_guard",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Apply low-speed/low-lateral command guard while approaching the uphill stepped grade (wp5->wp6).",
)
parser.add_argument(
    "--grade_ledge_corridor_half_w",
    type=float,
    default=2.4,
    help="Half-width of the uphill approach corridor where ledge guard is active (m).",
)
parser.add_argument(
    "--grade_ledge_lin_max",
    type=float,
    default=2.00,
    help="Max forward speed in ledge guard corridor (m/s).",
)
parser.add_argument(
    "--grade_ledge_lat_max",
    type=float,
    default=0.10,
    help="Max lateral speed in ledge guard corridor (m/s).",
)
parser.add_argument(
    "--grade_ledge_yaw_max",
    type=float,
    default=0.28,
    help="Max yaw rate in ledge guard corridor (rad/s).",
)
parser.add_argument(
    "--grade_ledge_yaw_gate",
    type=float,
    default=0.22,
    help="If |yaw_err| exceeds this in ledge guard corridor, reduce forward/lateral command (rad).",
)
parser.add_argument(
    "--grade_ledge_gate_lin",
    type=float,
    default=0.35,
    help="Max forward speed when yaw-gated inside ledge guard corridor (m/s).",
)
parser.add_argument(
    "--grade_stuck_recovery",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Detect low-progress leg-catch states near uphill grade and run short backoff recovery.",
)
parser.add_argument(
    "--grade_stuck_cmd_min",
    type=float,
    default=0.30,
    help="Minimum forward command considered as pushing while checking stuck condition (m/s).",
)
parser.add_argument(
    "--grade_stuck_progress_min",
    type=float,
    default=0.004,
    help="Minimum per-step distance reduction to consider normal progress toward waypoint (m/step).",
)
parser.add_argument(
    "--grade_stuck_trigger_steps",
    type=int,
    default=14,
    help="Consecutive low-progress steps before stuck recovery starts.",
)
parser.add_argument(
    "--grade_stuck_recover_steps",
    type=int,
    default=16,
    help="How long to run recovery command once stuck is detected (steps).",
)
parser.add_argument(
    "--grade_stuck_back_lin",
    type=float,
    default=-0.16,
    help="Recovery backoff forward command (negative = reverse, m/s).",
)
parser.add_argument(
    "--grade_stuck_recover_yaw",
    type=float,
    default=0.28,
    help="Recovery yaw-rate magnitude while backing off (rad/s).",
)
parser.add_argument(
    "--grade_stuck_cooldown_steps",
    type=int,
    default=10,
    help="Cooldown after recovery before re-arming stuck detection (steps).",
)
parser.add_argument(
    "--grade_center_engage_cte",
    type=float,
    default=0.45,
    help="Enable grade center assist only when |CTE| is below this threshold (m).",
)
parser.add_argument(
    "--grade_center_disengage_cte",
    type=float,
    default=1.40,
    help="If |CTE| exceeds this while active, release grade center assist (m).",
)
parser.add_argument(
    "--grade_peak_release_dist",
    type=float,
    default=1.20,
    help="Release distance around peak waypoint where centerline forcing is disabled (m).",
)
parser.add_argument(
    "--grade_peak_zone_dist",
    type=float,
    default=2.80,
    help="Peak safety zone radius around peak waypoint for command clamping and avoid relaxation (m).",
)
parser.add_argument(
    "--grade_peak_max_lin",
    type=float,
    default=0.45,
    help="Max forward speed in peak safety zone (m/s).",
)
parser.add_argument(
    "--grade_peak_max_lat",
    type=float,
    default=0.00,
    help="Max lateral speed in peak safety zone (m/s).",
)
parser.add_argument(
    "--grade_peak_max_yaw",
    type=float,
    default=0.30,
    help="Max yaw rate in peak safety zone (rad/s).",
)
parser.add_argument(
    "--grade_peak_near_emergency_depth",
    type=float,
    default=0.22,
    help="Allow near-avoid in peak safety zone only below this depth (m).",
)
parser.add_argument(
    "--grade_peak_disable_preview_avoid",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Disable preview avoid in peak safety zone.",
)
parser.add_argument(
    "--grade_disable_preview_avoid",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Ignore preview-only depth avoid on grade legs to prevent side drift.",
)
parser.add_argument(
    "--grade_disable_near_avoid",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Ignore near depth-avoid on grade legs (5->6, 6->7).",
)
parser.add_argument(
    "--cmd_update_interval_steps",
    type=int,
    default=4,
    help="Update target velocity command every N env steps (smooths high-level command jitter).",
)
parser.add_argument(
    "--cmd_slew_lin",
    type=float,
    default=1.8,
    help="Max linear command change rate (m/s^2) applied to vx, vy.",
)
parser.add_argument(
    "--cmd_slew_yaw",
    type=float,
    default=2.8,
    help="Max yaw command change rate (rad/s^2).",
)
parser.add_argument("--startup_hold_sec", type=float, default=5.0, help="Initial stand-still duration after spawn (seconds)")
parser.add_argument(
    "--startup_ramp_sec",
    type=float,
    default=1.5,
    help="After startup hold, linearly ramp command magnitude from 0 to full over this duration (seconds).",
)
parser.add_argument("--episode_length_s", type=float, default=120.0, help="Episode length for play before time_out reset (seconds)")
parser.add_argument(
    "--speed_mode",
    type=str,
    default="max",
    choices=["max", "realtime"],
    help="Simulation speed mode: max=run as fast as possible, realtime=sync wall-clock.",
)
parser.add_argument(
    "--realtime_factor",
    type=float,
    default=1.0,
    help="Target real-time factor when --speed_mode realtime (1.0 means real-time).",
)
parser.add_argument(
    "--demo_push_enable",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Inject periodic lateral disturbance (velocity impulse) to visualize disturbance rejection.",
)
parser.add_argument(
    "--demo_push_interval_sec",
    type=float,
    default=4.0,
    help="Seconds between disturbance injections.",
)
parser.add_argument(
    "--demo_push_duration_sec",
    type=float,
    default=0.20,
    help="Duration of each disturbance injection (seconds).",
)
parser.add_argument(
    "--demo_push_lin_vel",
    type=float,
    default=0.9,
    help="Injected linear velocity magnitude for disturbance (m/s).",
)
parser.add_argument(
    "--demo_push_axis",
    type=str,
    default="y",
    choices=["x", "y"],
    help="World-frame axis used for disturbance injection.",
)
parser.add_argument(
    "--demo_push_random_dir",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Randomize disturbance direction (+/-) each injection.",
)
parser.add_argument(
    "--sim_time_scale",
    type=float,
    default=1.0,
    help="Scale simulation time per step (e.g., 2.0 means ~2x faster simulated time; may reduce fidelity).",
)
parser.add_argument(
    "--depth_cam_scale",
    type=float,
    default=1.0,
    help="Scale factor for depth camera resolution to improve throughput (0.5 -> half width/height).",
)
parser.add_argument(
    "--depth_update_every",
    type=int,
    default=2,
    help="Update depth camera every N env steps (higher is faster, but less reactive).",
)
parser.add_argument(
    "--planner_dynamic_obstacles",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use depth-based dynamic obstacle injection in nav2-like planner.",
)
parser.add_argument(
    "--waypoint_obstacle_avoid",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Enable depth-based obstacle avoidance while following waypoints.",
)
parser.add_argument("--avoid_stop_depth", type=float, default=1.40, help="Stop+turn threshold from front depth (m)")
parser.add_argument("--avoid_slow_depth", type=float, default=3.00, help="Slowdown threshold from front depth (m)")
parser.add_argument("--avoid_release_depth", type=float, default=4.80, help="Release threshold after avoid latch (m)")
parser.add_argument("--avoid_latch_steps", type=int, default=60, help="Hold avoid turn for this many steps when close")
parser.add_argument("--avoid_yaw_k", type=float, default=2.8, help="Yaw gain for depth-based avoidance")
parser.add_argument("--avoid_min_turn", type=float, default=0.90, help="Minimum turn rate while stopping for obstacle")
parser.add_argument("--avoid_preview_stop_depth", type=float, default=5.30, help="Early floor-obstacle hard slowdown depth (m)")
parser.add_argument("--avoid_preview_slow_depth", type=float, default=5.80, help="Early floor-obstacle gentle slowdown depth (m)")
parser.add_argument(
    "--avoid_preview_release_depth",
    type=float,
    default=5.95,
    help="Release depth for preview-avoid hysteresis (m).",
)
parser.add_argument(
    "--avoid_preview_latch_steps",
    type=int,
    default=80,
    help="Hold preview-avoid for this many steps near threshold to prevent toggle.",
)
parser.add_argument(
    "--avoid_lateral",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Allow lateral (vy) sidestep during obstacle avoidance.",
)
parser.add_argument("--avoid_lat_k", type=float, default=0.90, help="Lateral sidestep gain from left-right depth bias.")
parser.add_argument("--avoid_lat_max", type=float, default=0.65, help="Max lateral sidestep speed during avoidance (m/s).")
parser.add_argument(
    "--avoid_floor_stop_depth",
    type=float,
    default=1.30,
    help="Emergency stop threshold for very-low floor obstacles from bottom-center depth (m).",
)
parser.add_argument(
    "--avoid_floor_preview_depth",
    type=float,
    default=2.60,
    help="Preview threshold for floor obstacles from bottom-center depth (m).",
)
parser.add_argument("--avoid_side_depth", type=float, default=3.80, help="Side-strip preview threshold (m).")
parser.add_argument("--avoid_center_preview_depth", type=float, default=5.60, help="Center preview threshold (m).")

# Pipe-follow shaping
parser.add_argument("--search_yaw", type=float, default=0.10, help="Yaw rate while pipe not detected")
parser.add_argument("--search_lin", type=float, default=0.0, help="Forward speed while searching pipe")
parser.add_argument("--no_pipe_hold_steps", type=int, default=120, help="Keep standing this many steps before scan")
parser.add_argument("--scan_flip_steps", type=int, default=240, help="Flip scan direction every N steps")
parser.add_argument(
    "--safe_idle_no_pipe",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="When pipe not detected, bypass policy and send zero joint actions for stability",
)
parser.add_argument("--pipe_min_pixels", type=int, default=90, help="Minimum orange pixels to accept detection")
parser.add_argument("--pipe_target_depth", type=float, default=1.6, help="Desired pipe distance (m)")
parser.add_argument("--pipe_depth_k", type=float, default=0.9, help="Forward gain from depth error")
parser.add_argument("--pipe_yaw_k", type=float, default=1.4, help="Yaw gain from horizontal pixel offset")
parser.add_argument(
    "--debug",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Print runtime debug logs (--no-debug to disable)",
)
parser.add_argument("--debug_every", type=int, default=20, help="Periodic debug interval in env steps")
parser.add_argument(
    "--disable_body_contact_termination",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Disable body_contact termination for factory bring-up (default keeps termination enabled)",
)
parser.add_argument(
    "--safety_ground_z",
    type=float,
    default=-0.04,
    help="Z height of fallback safety ground plane (kept below map floor to reduce visual overlap)",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Try to disable main-loop rate limit when running in max-speed mode.
if args_cli.speed_mode == "max":
    try:
        import carb

        _settings = carb.settings.get_settings()
        _settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
        _settings.set_int("/app/runLoops/main/rateLimitFrequency", 0)
        _settings.set_bool("/app/renderer/vsync", False)
    except Exception:
        pass

from rsl_rl.runners import OnPolicyRunner

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
except ImportError:
    from isaaclab_rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import NUCLEUS_ASSET_ROOT_DIR, check_file_path
from env_spot_rough_depth import SpotRoughDepthEnvCfg_PLAY
from nav2_like_planner import build_planner_from_usda, inject_dynamic_obstacles_from_depth, path_lookahead_target
from rsl_rl_cfg_spot_rough_depth import SpotRoughDepthPPORunnerCfg


def _quat_wxyz_to_yaw(q: torch.Tensor) -> torch.Tensor:
    """q shape: (N, 4), in (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _wrap_to_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _apply_raw_yaw_guard(cmd: torch.Tensor, yaw_err: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Limit raw waypoint command when heading error is large to prevent tip-over."""
    if not bool(args_cli.raw_yaw_guard):
        return cmd, False

    guard_thr = float(max(0.10, args_cli.raw_yaw_guard_thresh))
    stop_thr = float(max(guard_thr + 0.05, args_cli.raw_yaw_guard_stop))
    guard_mask = torch.abs(yaw_err) > guard_thr
    if not bool(torch.any(guard_mask).item()):
        return cmd, False

    fwd_cap = float(max(0.0, min(args_cli.max_lin, args_cli.raw_yaw_guard_fwd_max)))
    cmd[guard_mask, 0] = torch.clamp(cmd[guard_mask, 0], -0.03, fwd_cap)
    cmd[guard_mask, 1] = 0.0

    severe_mask = guard_mask & (torch.abs(yaw_err) > stop_thr)
    if bool(torch.any(severe_mask).item()):
        cmd[severe_mask, 0] = 0.0
    return cmd, True


def _project_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Project point p to segment a->b.

    Returns:
        cte, t, cx, cy, ux, uy, nx, ny
    where cte is signed cross-track error against left-normal n.
    """
    sx = bx - ax
    sy = by - ay
    l2 = sx * sx + sy * sy
    if l2 <= 1.0e-9:
        return 0.0, 0.0, ax, ay, 1.0, 0.0, 0.0, 1.0
    ll = math.sqrt(l2)
    ux = sx / ll
    uy = sy / ll
    nx = -uy
    ny = ux
    t = ((px - ax) * sx + (py - ay) * sy) / l2
    t = max(0.0, min(1.0, t))
    cx = ax + t * sx
    cy = ay + t * sy
    cte = (px - cx) * nx + (py - cy) * ny
    return cte, t, cx, cy, ux, uy, nx, ny


def _grade_centerline_cmd(
    px: float,
    py: float,
    yaw: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    dist_to_goal: float,
    k_lin: float,
    max_lin: float,
    grade_max_lin: float,
    grade_center_k: float,
    grade_center_max: float,
    k_yaw: float,
    max_yaw: float,
) -> tuple[float, float, float, float, float]:
    cte, _, _, _, ux, uy, nx, ny = _project_to_segment(px, py, ax, ay, bx, by)
    v_fwd = max(0.0, min(max_lin, grade_max_lin, k_lin * max(0.0, dist_to_goal)))
    v_cte = max(-grade_center_max, min(grade_center_max, -grade_center_k * cte))
    yaw_ref = math.atan2(uy, ux)
    yaw_err = _wrap_to_pi(yaw_ref - yaw)
    if abs(yaw_err) > 0.70:
        v_fwd = 0.0
    w = max(-max_yaw, min(max_yaw, k_yaw * yaw_err))
    vwx = v_fwd * ux + v_cte * nx
    vwy = v_fwd * uy + v_cte * ny
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    vbx = cy * vwx + sy * vwy
    vby = -sy * vwx + cy * vwy
    return vbx, vby, w, cte, yaw_err


def _parse_waypoints_inline(s: str) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    for item in s.split(";"):
        item = item.strip()
        if not item:
            continue
        if "," in item:
            a, b = item.split(",", 1)
        else:
            a, b = item.split(None, 1)
        points.append((float(a), float(b)))
    return points


def _load_waypoints(path: str) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "," in line:
                a, b = line.split(",", 1)
            else:
                a, b = line.split(None, 1)
            points.append((float(a), float(b)))
    return points


def _latest_run(log_base: str) -> str | None:
    if not os.path.isdir(log_base):
        return None
    runs = [d for d in os.listdir(log_base) if os.path.isdir(os.path.join(log_base, d))]
    if not runs:
        return None
    runs.sort(key=lambda d: os.path.getmtime(os.path.join(log_base, d)))
    return runs[-1]


def _resolve_checkpoint(log_base: str, run_name: str, checkpoint: str) -> str | None:
    run_dir = os.path.join(log_base, run_name)
    if not os.path.isdir(run_dir):
        return None

    ckpt_key = (checkpoint or "").strip()
    if ckpt_key in ("", "latest"):
        ckpt_key = "latest"

    # Auto mode: select newest numeric checkpoint in this run.
    if ckpt_key == "latest":
        candidates = sorted(
            [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")],
            key=lambda x: int(x.split("_")[1].split(".")[0]) if x.split("_")[1].split(".")[0].isdigit() else -1,
        )
        if candidates:
            return os.path.join(run_dir, candidates[-1])
        direct_last = os.path.join(run_dir, "model_last.pt")
        if os.path.exists(direct_last):
            return direct_last
        return None

    direct = os.path.join(run_dir, ckpt_key)
    if os.path.exists(direct):
        return direct

    if ckpt_key == "model_last.pt":
        candidates = sorted(
            [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")],
            key=lambda x: int(x.split("_")[1].split(".")[0]) if x.split("_")[1].split(".")[0].isdigit() else -1,
        )
        if candidates:
            return os.path.join(run_dir, candidates[-1])

    return None


def _latest_pt_in_tree(dir_path: str) -> str | None:
    if not os.path.isdir(dir_path):
        return None
    pts: list[str] = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.endswith(".pt"):
                p = os.path.join(root, f)
                if os.path.isfile(p):
                    pts.append(p)
    if not pts:
        return None
    pts.sort(key=os.path.getmtime)
    return pts[-1]


def _resolve_usd_input_path(path_in: str) -> str:
    """Resolve local/Nucleus USD paths robustly.

    Supports:
    - local absolute/relative file path
    - omniverse/http URLs
    - shorthand paths like '/Isaac/...', '/NVIDIA/...'
    """
    p = (path_in or "").strip()
    if not p:
        raise ValueError("Empty USD path input.")

    # Keep explicit remote URLs as-is.
    if p.startswith(("omniverse://", "http://", "https://")):
        if check_file_path(p) != 0:
            return p
        raise FileNotFoundError(f"USD file not found at remote path: '{p}'")

    # Local file first.
    local_abs = os.path.abspath(p)
    if os.path.isfile(local_abs):
        return local_abs

    # Nucleus shorthand support.
    candidates: list[str] = []
    if p.startswith("/Isaac/") or p.startswith("/NVIDIA/"):
        if NUCLEUS_ASSET_ROOT_DIR:
            candidates.append(f"{NUCLEUS_ASSET_ROOT_DIR}{p}")
        # Some setups expose the root directly without '/Assets'.
        candidates.append(f"omniverse://localhost{p}")
    else:
        # Already absolute-ish remote without scheme (rare); keep as fallback.
        candidates.append(p)

    for c in candidates:
        if check_file_path(c) != 0:
            return c

    raise FileNotFoundError(
        "USD file not found. Tried local and nucleus candidates: "
        + ", ".join([local_abs, *candidates])
    )


def _build_env_cfg(waypoints: List[Tuple[float, float]] | None = None):
    env_cfg = SpotRoughDepthEnvCfg_PLAY()
    # Match baseline training physics material defaults.
    env_cfg.sim.physics_material.static_friction = 1.0
    env_cfg.sim.physics_material.dynamic_friction = 1.0
    env_cfg.sim.physics_material.friction_combine_mode = "multiply"
    env_cfg.sim.physics_material.restitution_combine_mode = "multiply"

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.env_spacing = 4.0
    if getattr(args_cli, "episode_length_s", 0.0) > 0.0:
        env_cfg.episode_length_s = float(args_cli.episode_length_s)

    # Optional simulation-time acceleration for demo throughput.
    sim_time_scale = float(max(0.25, min(4.0, args_cli.sim_time_scale)))
    if abs(sim_time_scale - 1.0) > 1.0e-6:
        env_cfg.sim.dt = float(env_cfg.sim.dt) * sim_time_scale
        if hasattr(env_cfg.scene, "contact_forces") and getattr(env_cfg.scene, "contact_forces", None) is not None:
            env_cfg.scene.contact_forces.update_period = float(env_cfg.sim.dt)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (-10.0, -5.0, 5.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)

    # Factory map as terrain source.
    env_cfg.scene.terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=_resolve_usd_input_path(args_cli.usd),
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    # RayCaster currently supports a single mesh prim path.
    # Use height-scan proxy mesh authored in generate_factory_usd.py.
    if env_cfg.scene.height_scanner is not None:
        env_cfg.scene.height_scanner.mesh_prim_paths = ["/World/ground/terrain"]

    # Safety collision floor so robot cannot fall through custom-map geometry.
    env_cfg.scene.safety_ground = AssetBaseCfg(
        prim_path="/World/safety_ground",
        spawn=sim_utils.GroundPlaneCfg(
            color=(0.82, 0.82, 0.82),
            size=(220.0, 120.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            )
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, args_cli.safety_ground_z)),
    )

    # Path-following script writes velocity command every step.
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "heading_command"):
        env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.debug_vis = True
    # Allow reverse command in play mode.
    # Baseline rough-depth train cfg uses forward-only x range (min > 0), which
    # clips stuck-recovery/avoid backoff commands and prevents actual backing up.
    backoff_min_x = float(min(-0.05, args_cli.grade_stuck_back_lin, -0.10))
    if hasattr(env_cfg.commands.base_velocity, "ranges"):
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (backoff_min_x, float(max(0.2, args_cli.max_lin)))
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (
            -float(max(0.1, args_cli.max_lat)),
            float(max(0.1, args_cli.max_lat)),
        )
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (
            -float(max(0.1, args_cli.max_yaw)),
            float(max(0.1, args_cli.max_yaw)),
        )

    # Avoid terrain-curriculum side effects in custom map mode.
    env_cfg.curriculum = None
    # Disable all reset/termination criteria for pure behavior observation.
    # User can observe post-collision behavior without automatic episode reset.
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if hasattr(env_cfg.terminations, "terrain_out_of_bounds"):
        env_cfg.terminations.terrain_out_of_bounds = None
    if hasattr(env_cfg.terminations, "body_contact"):
        env_cfg.terminations.body_contact = None

    # Play-stability overrides: disable heavy randomization used for training.
    if hasattr(env_cfg.events, "add_base_mass"):
        env_cfg.events.add_base_mass = None
    if hasattr(env_cfg.events, "base_external_force_torque"):
        env_cfg.events.base_external_force_torque = None
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None

    # Make reset deterministic and non-explosive.
    if hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        env_cfg.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
    if hasattr(env_cfg.events, "reset_robot_joints") and env_cfg.events.reset_robot_joints is not None:
        env_cfg.events.reset_robot_joints.params["position_range"] = (-0.02, 0.02)
        env_cfg.events.reset_robot_joints.params["velocity_range"] = (-0.1, 0.1)

    # Waypoint-navigation spawn: selected waypoint position and next-segment heading.
    spawn_x, spawn_y, spawn_z = -62.0, 0.0, 0.70
    spawn_yaw = 0.0
    if waypoints:
        start_idx = int(max(0, min(len(waypoints) - 1, int(args_cli.start_wp_index) - 1)))
        spawn_x, spawn_y = float(waypoints[start_idx][0]), float(waypoints[start_idx][1])
        next_idx = start_idx + 1 if start_idx < len(waypoints) - 1 else start_idx
        if len(waypoints) >= 2 and next_idx != start_idx:
            dx0 = float(waypoints[next_idx][0] - waypoints[start_idx][0])
            dy0 = float(waypoints[next_idx][1] - waypoints[start_idx][1])
            if abs(dx0) + abs(dy0) > 1.0e-6:
                spawn_yaw = math.atan2(dy0, dx0)
    env_cfg.scene.robot.init_state.pos = (spawn_x, spawn_y, spawn_z)
    env_cfg.scene.robot.init_state.rot = (math.cos(0.5 * spawn_yaw), 0.0, 0.0, math.sin(0.5 * spawn_yaw))
    # Pipe-follow needs RGB+depth. Waypoint mode can run depth-only for better throughput.
    front_cam = getattr(env_cfg.scene, "front_depth_camera", None)
    if front_cam is not None:
        if args_cli.control_mode == "pipe_follow":
            front_cam.data_types = ["rgb", "distance_to_camera"]
        else:
            front_cam.data_types = ["distance_to_camera"]
        cam_scale = float(max(0.25, min(1.0, args_cli.depth_cam_scale)))
        if abs(cam_scale - 1.0) > 1.0e-6:
            w0 = int(getattr(front_cam, "width", 64))
            h0 = int(getattr(front_cam, "height", 48))
            w1 = max(24, int(round(w0 * cam_scale)))
            h1 = max(18, int(round(h0 * cam_scale)))
            front_cam.width = w1
            front_cam.height = h1
        try:
            step_dt_cfg = float(getattr(env_cfg.sim, "dt", 0.002)) * float(getattr(env_cfg, "decimation", 1))
            depth_every = max(1, int(args_cli.depth_update_every))
            front_cam.update_period = float(step_dt_cfg) * float(depth_every)
        except Exception:
            pass
    return env_cfg


def _check_height_scanner_coverage(env_cfg) -> None:
    """Runtime diagnostic: verify scanner mesh root exists and is usable."""
    try:
        import omni.usd  # type: ignore
    except Exception:
        print("[WARN] Scanner coverage check skipped: omni.usd not available.")
        return

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[WARN] Scanner coverage check skipped: USD stage not ready.")
        return

    scanner = getattr(env_cfg.scene, "height_scanner", None)
    mesh_roots = list(getattr(scanner, "mesh_prim_paths", []) or [])
    if not mesh_roots:
        print("[WARN] Scanner coverage check: no mesh_prim_paths set.")
        return

    root = str(mesh_roots[0])
    prim = stage.GetPrimAtPath(root)
    if not prim or not prim.IsValid():
        print(f"[WARN] Height scanner mesh prim not found: {root}")
        return
    first_mesh = None
    for p in stage.Traverse():
        pp = str(p.GetPath())
        if pp.startswith(root) and p.GetTypeName() == "Mesh":
            first_mesh = pp
            break
    if first_mesh is None:
        print(f"[WARN] Height scanner root found but no Mesh child under: {root}")
    else:
        print(f"[INFO] Height scanner root found: {root} (first_mesh={first_mesh})")


def _pipe_cmd_from_camera(
    base_env,
    min_pixels: int,
    target_depth: float,
    depth_k: float,
    yaw_k: float,
    search_lin: float,
    search_yaw: float,
    max_lin: float,
    max_yaw: float,
) -> tuple[torch.Tensor, bool, float, float, int]:
    cam = base_env.scene.sensors["front_depth_camera"]
    rgb = cam.data.output.get("rgb", None)
    depth = cam.data.output.get("distance_to_camera", None)

    if rgb is None or depth is None:
        cmd = torch.zeros((base_env.num_envs, 3), device=base_env.device, dtype=torch.float32)
        cmd[:, 0] = search_lin
        cmd[:, 2] = search_yaw
        return cmd, False, 0.0, float("inf"), 0

    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    rgbf = rgb.float()
    if torch.max(rgbf) > 1.5:
        rgbf = rgbf / 255.0

    r = rgbf[..., 0]
    g = rgbf[..., 1]
    b = rgbf[..., 2]

    # Orange mask (wider bounds for lighting variation in Isaac Sim).
    orange = (r > 0.45) & (g > 0.12) & (g < 0.82) & (b < 0.45) & (r > g * 1.05) & (g > b * 0.9)
    count = int(torch.sum(orange[0]).item())

    cmd = torch.zeros((base_env.num_envs, 3), device=base_env.device, dtype=torch.float32)

    if count < min_pixels:
        cmd[:, 0] = search_lin
        cmd[:, 2] = search_yaw
        return cmd, False, 0.0, float("inf"), count

    h = orange.shape[1]
    w = orange.shape[2]
    xs = torch.linspace(-1.0, 1.0, steps=w, device=base_env.device).view(1, 1, w)
    ys = torch.linspace(-1.0, 1.0, steps=h, device=base_env.device).view(1, h, 1)
    m = orange.float()
    m_sum = torch.clamp(m.sum(dim=(1, 2), keepdim=True), min=1.0)
    cx = (m * xs).sum(dim=(1, 2), keepdim=True) / m_sum
    _ = (m * ys).sum(dim=(1, 2), keepdim=True) / m_sum

    masked_depth = torch.where(orange, depth, torch.full_like(depth, float("nan")))
    mean_depth = torch.nanmean(masked_depth[0]).item()
    if not math.isfinite(mean_depth):
        mean_depth = float(torch.clamp(torch.nanmean(depth[0]), 0.2, 6.0).item())

    yaw_cmd = float(torch.clamp(-yaw_k * cx[0, 0, 0], -max_yaw, max_yaw).item())
    fwd_cmd = depth_k * (mean_depth - target_depth)
    fwd_cmd = float(max(0.0, min(max_lin, fwd_cmd)))

    cmd[:, 0] = fwd_cmd
    cmd[:, 1] = 0.0
    cmd[:, 2] = yaw_cmd
    return cmd, True, float(cx[0, 0, 0].item()), float(mean_depth), count


def _waypoint_avoid_from_depth(
    base_env,
    cmd_in: torch.Tensor,
    stop_depth: float,
    slow_depth: float,
    preview_stop_depth: float,
    preview_slow_depth: float,
    yaw_k: float,
    min_turn: float,
    max_yaw: float,
    max_lat: float,
    use_lateral: bool,
    lat_k: float,
    lat_max: float,
    floor_stop_depth: float,
    floor_preview_depth: float,
    side_preview_depth: float,
    center_preview_depth: float,
    ignore_floor_for_near: bool = False,
) -> tuple[torch.Tensor, bool, float, float, float, str]:
    """Override waypoint cmd when obstacle is too close in front camera depth."""
    try:
        cam = base_env.scene.sensors["front_depth_camera"]
        depth = cam.data.output.get("distance_to_camera", None)
    except Exception:
        return cmd_in, False, float("inf"), 0.0, 0.0, "none"

    if depth is None:
        return cmd_in, False, float("inf"), 0.0, 0.0, "none"
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    depth = torch.nan_to_num(depth, nan=6.0, posinf=6.0, neginf=0.0)
    depth = torch.clamp(depth, 0.0, 6.0)

    h, w = depth.shape[1], depth.shape[2]
    h0, h1 = int(0.30 * h), int(0.88 * h)
    w0, w1 = int(0.28 * w), int(0.72 * w)
    lh0, lh1 = int(0.58 * h), int(0.98 * h)
    lw0, lw1 = int(0.20 * w), int(0.80 * w)
    if h1 <= h0 or w1 <= w0:
        return cmd_in, False, float("inf"), 0.0, 0.0, "none"

    center_patch = depth[0, h0:h1, w0:w1].reshape(-1)
    if center_patch.numel() == 0:
        return cmd_in, False, float("inf"), 0.0, 0.0, "none"
    lower_patch = depth[0, lh0:lh1, lw0:lw1].reshape(-1) if (lh1 > lh0 and lw1 > lw0) else center_patch

    # Drop invalid near-zero values before quantile computation.
    center_valid = center_patch[center_patch > 0.20]
    lower_valid = lower_patch[lower_patch > 0.20]
    if center_valid.numel() < 16:
        center_valid = center_patch
    if lower_valid.numel() < 16:
        lower_valid = lower_patch

    # Center depth detects large frontal obstacles; lower depth detects low floor obstacles.
    center_depth = float(torch.quantile(center_valid, 0.25).item())
    lower_depth = float(torch.quantile(lower_valid, 0.08).item())
    preview_depth = float(torch.quantile(lower_valid, 0.03).item())

    left_depth = float(torch.mean(depth[0, lh0:lh1, : w // 2]).item())
    right_depth = float(torch.mean(depth[0, lh0:lh1, w // 2 :]).item())
    # Side strips catch thin side obstacles that center-depth misses.
    slw = max(2, int(0.18 * w))
    side_left_patch = depth[0, lh0:lh1, :slw].reshape(-1)
    side_right_patch = depth[0, lh0:lh1, w - slw :].reshape(-1)
    side_left_valid = side_left_patch[side_left_patch > 0.20]
    side_right_valid = side_right_patch[side_right_patch > 0.20]
    if side_left_valid.numel() < 8:
        side_left_valid = side_left_patch
    if side_right_valid.numel() < 8:
        side_right_valid = side_right_patch
    side_left_depth = float(torch.quantile(side_left_valid, 0.05).item())
    side_right_depth = float(torch.quantile(side_right_valid, 0.05).item())
    side_depth = min(side_left_depth, side_right_depth)
    # Bottom-center strip catches low floor obstacles (pipes/cable trays) that broad
    # center/lower quantiles may miss.
    fh0, fh1 = int(0.84 * h), int(0.995 * h)
    fw0, fw1 = int(0.40 * w), int(0.60 * w)
    floor_patch = depth[0, fh0:fh1, fw0:fw1].reshape(-1) if (fh1 > fh0 and fw1 > fw0) else lower_patch
    floor_valid = floor_patch[floor_patch > 0.15]
    if floor_valid.numel() < 8:
        floor_valid = floor_patch
    floor_depth = float(torch.quantile(floor_valid, 0.02).item())
    near_frac = float((lower_valid < 2.5).float().mean().item()) if lower_valid.numel() > 0 else 0.0
    danger_depth = min(center_depth, lower_depth, side_depth, floor_depth)
    near_depth = min(center_depth, lower_depth, side_depth) if ignore_floor_for_near else danger_depth

    # positive => left side is more open
    clear_bias = left_depth - right_depth
    yaw_bias = float(max(-max_yaw, min(max_yaw, yaw_k * clear_bias)))
    lat_cap = float(max(0.0, min(max_lat, lat_max)))
    lat_bias_cmd = 0.0
    if use_lateral and lat_cap > 1.0e-4:
        lat_bias_cmd = float(max(-lat_cap, min(lat_cap, lat_k * clear_bias)))

    cmd = cmd_in.clone()
    active = False
    avoid_yaw = 0.0
    avoid_mode = "none"
    stop_depth = min(stop_depth, slow_depth)
    slow_depth = max(slow_depth, stop_depth + 1.0e-3)
    preview_stop_depth = min(preview_stop_depth, preview_slow_depth)
    preview_slow_depth = max(preview_slow_depth, preview_stop_depth + 1.0e-3)
    side_preview_depth = max(stop_depth + 1.0e-3, float(side_preview_depth))
    center_preview_depth = max(preview_stop_depth, float(center_preview_depth))

    if near_depth < stop_depth:
        active = True
        avoid_mode = "near"
        # Emergency near-obstacle: stop (or very slight back-off if extremely close), then turn.
        cmd[:, 0] = -0.08 if near_depth < 0.70 * stop_depth else 0.0
        if use_lateral:
            cmd[:, 1] = lat_bias_cmd if abs(lat_bias_cmd) > 1.0e-4 else (0.25 if clear_bias >= 0.0 else -0.25)
        else:
            cmd[:, 1] = 0.0
        if abs(yaw_bias) < min_turn:
            yaw_bias = min_turn if clear_bias >= 0.0 else -min_turn
        avoid_yaw = float(max(-max_yaw, min(max_yaw, yaw_bias)))
        cmd[:, 2] = avoid_yaw
    elif near_depth < slow_depth:
        active = True
        avoid_mode = "near"
        alpha = (near_depth - stop_depth) / max(1.0e-6, (slow_depth - stop_depth))
        alpha = float(max(0.0, min(1.0, alpha)))
        cmd[:, 0] = torch.clamp(cmd[:, 0] * alpha, -0.10, 0.35)
        cmd[:, 1] = float(max(-lat_cap, min(lat_cap, lat_bias_cmd)))
        cmd[:, 2] = torch.clamp(cmd[:, 2] + 1.0 * yaw_bias, -max_yaw, max_yaw)
        avoid_yaw = float(cmd[0, 2].item())
    elif (
        (preview_depth < preview_stop_depth)
        or (center_depth < center_preview_depth)
        or (floor_depth < floor_preview_depth)
        or (lower_depth < preview_slow_depth and near_frac > 0.010)
        or (side_depth < side_preview_depth)
    ):
        # Far preview avoid: low floor obstacle appears in lower camera band.
        # Keep moving, but clamp speed aggressively to prevent high-speed body contact.
        active = True
        avoid_mode = "preview"
        alpha_front = (lower_depth - preview_stop_depth) / max(1.0e-6, (preview_slow_depth - preview_stop_depth))
        alpha_front = float(max(0.0, min(1.0, alpha_front)))
        alpha_side = (side_depth - stop_depth) / max(1.0e-6, (side_preview_depth - stop_depth))
        alpha_side = float(max(0.0, min(1.0, alpha_side)))
        alpha_floor = (floor_depth - floor_stop_depth) / max(1.0e-6, (floor_preview_depth - floor_stop_depth))
        alpha_floor = float(max(0.0, min(1.0, alpha_floor)))
        alpha = min(alpha_front, alpha_side, alpha_floor)
        preview_cap = 0.35 + 1.00 * alpha
        cmd[:, 0] = torch.clamp(cmd[:, 0], -0.05, preview_cap)
        cmd[:, 1] = float(max(-lat_cap, min(lat_cap, 0.8 * lat_bias_cmd)))
        cmd[:, 2] = torch.clamp(cmd[:, 2] + 0.65 * yaw_bias, -max_yaw, max_yaw)
        avoid_yaw = float(cmd[0, 2].item())

    depth_metric = min(center_depth, lower_depth, side_depth, floor_depth) if avoid_mode in ("preview", "none") else near_depth
    return cmd, active, depth_metric, clear_bias, avoid_yaw, avoid_mode


def main() -> None:
    if args_cli.num_envs != 1:
        print("[WARN] This script currently supports num_envs=1. Forcing 1.")

    if args_cli.task not in gym.registry:
        gym.register(
            id=args_cli.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
        )

    waypoints: List[Tuple[float, float]] = []
    start_wp_idx = 0
    if args_cli.control_mode == "waypoint":
        waypoints = _load_waypoints(args_cli.waypoints_file) if args_cli.waypoints_file else _parse_waypoints_inline(args_cli.waypoints)
        if not waypoints:
            raise ValueError("No waypoints were parsed. Provide --waypoints or --waypoints_file.")
        start_wp_idx = int(max(0, min(len(waypoints) - 1, int(args_cli.start_wp_index) - 1)))

    env_cfg = _build_env_cfg(waypoints if args_cli.control_mode == "waypoint" else None)
    try:
        ct = getattr(env_cfg.commands.base_velocity, "class_type", None)
        print(f"[INFO] pre-make base_velocity.class_type={getattr(ct, '__name__', ct)}")
    except Exception:
        pass
    print(f"[INFO] Resolved map USD: {env_cfg.scene.terrain.usd_path}")
    if getattr(env_cfg.scene, "height_scanner", None) is not None:
        print(f"[INFO] Height scanner roots(cfg): {list(env_cfg.scene.height_scanner.mesh_prim_paths)}")
    print(f"[INFO] Sim time scale: x{float(max(0.25, min(4.0, args_cli.sim_time_scale))):.2f}")
    front_cam = getattr(env_cfg.scene, "front_depth_camera", None)
    if front_cam is not None:
        dtype_list = getattr(front_cam, "data_types", [])
        upd = float(getattr(front_cam, "update_period", 0.0) or 0.0)
        print(
            "[INFO] Depth camera: "
            f"{int(front_cam.width)}x{int(front_cam.height)} "
            f"(scale={float(max(0.25, min(1.0, args_cli.depth_cam_scale))):.2f}, "
            f"update_every={max(1, int(args_cli.depth_update_every))}, "
            f"types={list(dtype_list)}, update_period={upd:.4f}s)"
        )
    else:
        # Height-only environment: disable depth-dependent runtime modules.
        if args_cli.waypoint_obstacle_avoid:
            print("[INFO] No front depth camera in env; disabling --waypoint_obstacle_avoid.")
            args_cli.waypoint_obstacle_avoid = False
        if args_cli.planner_dynamic_obstacles:
            print("[INFO] No front depth camera in env; disabling --planner_dynamic_obstacles.")
            args_cli.planner_dynamic_obstacles = False
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r", encoding="utf-8") as _f:
            gov = _f.read().strip()
        if gov == "powersave":
            print("[WARN] CPU governor is 'powersave'. This can cap RTF. Consider switching to 'performance'.")
    except Exception:
        pass
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    _check_height_scanner_coverage(env_cfg)

    # Resolve rough model path from local model folder.
    model_local_ckpt = _latest_pt_in_tree(MODEL_DIR)

    if args_cli.rough_ckpt_path:
        rough_ckpt = os.path.abspath(args_cli.rough_ckpt_path)
        rough_src = "(direct path)"
    elif model_local_ckpt is not None:
        rough_ckpt = model_local_ckpt
        rough_src = "(models latest .pt)"
    else:
        raise RuntimeError(
            f"No .pt model found under '{MODEL_DIR}'. "
            "Place a checkpoint in the models folder or pass --rough_ckpt_path."
        )

    if not os.path.exists(rough_ckpt):
        raise RuntimeError(f"Rough checkpoint path does not exist: {rough_ckpt}")

    print(f"[INFO] Rough model: {rough_ckpt} {rough_src}")
    print(f"[INFO] Control mode: {args_cli.control_mode}")
    if args_cli.control_mode == "waypoint" and bool(args_cli.waypoint_raw_cmd):
        print("[INFO] Waypoint raw cmd mode: on (safety shaping disabled)")
        args_cli.grade_center_assist = False
        args_cli.grade_ledge_guard = False
        args_cli.grade_stuck_recovery = False
        # Keep stair zone active so stair geometry can be relaxed in obstacle avoid.
        args_cli.stair_motion_constraints = False
        args_cli.cmd_update_interval_steps = 1
        args_cli.cmd_slew_lin = 1.0e6
        args_cli.cmd_slew_yaw = 1.0e6
    if args_cli.control_mode == "waypoint":
        print(f"[INFO] Waypoints: {waypoints}")
        print(f"[INFO] Start waypoint: {start_wp_idx + 1}/{len(waypoints)}")

    # Load single rough policy.
    rough_runner_cfg = SpotRoughDepthPPORunnerCfg()
    rough_runner = OnPolicyRunner(env, rough_runner_cfg.to_dict(), log_dir=None, device=env.device)
    rough_runner.load(rough_ckpt)

    rough_policy = rough_runner.get_inference_policy(device=env.device)

    obs_out = env.get_observations()
    obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out

    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    robot = base_env.scene["robot"]
    cmd_term = base_env.command_manager.get_term("base_velocity")
    print(f"[INFO] base_velocity term: {cmd_term.__class__.__name__}")
    # Force command debug visualization at runtime (green/blue arrows).
    try:
        cmd_term.set_debug_vis(True)
    except Exception as e:
        print(f"[WARN] Failed to enable term debug vis: {e}")
    try:
        base_env.command_manager.set_debug_vis(True)
    except Exception as e:
        print(f"[WARN] Failed to enable manager debug vis: {e}")
    env_action_scale = float(getattr(base_env.cfg.actions.joint_pos, "scale", 0.2))
    rough_action_gain = 0.28 / max(env_action_scale, 1.0e-6)
    print(f"[INFO] Action scale align: env={env_action_scale:.3f} rough_gain={rough_action_gain:.3f}")
    step_dt = float(getattr(base_env, "step_dt", 0.0) or 0.0)
    if step_dt <= 0.0:
        step_dt = float(getattr(env_cfg.sim, "dt", 0.02)) * float(getattr(env_cfg, "decimation", 1))
    startup_hold_steps = max(0, int(round(max(0.0, args_cli.startup_hold_sec) / max(step_dt, 1.0e-6))))
    if startup_hold_steps > 0:
        print(
            f"[INFO] Startup hold: {args_cli.startup_hold_sec:.2f}s "
            f"({startup_hold_steps} steps @ dt={step_dt:.4f}s)"
        )
    startup_ramp_steps = max(0, int(round(max(0.0, args_cli.startup_ramp_sec) / max(step_dt, 1.0e-6))))
    if startup_ramp_steps > 0:
        print(
            f"[INFO] Startup ramp: {args_cli.startup_ramp_sec:.2f}s "
            f"({startup_ramp_steps} steps @ dt={step_dt:.4f}s)"
        )
    speed_mode = str(args_cli.speed_mode).strip().lower()
    rtf_target = max(1.0e-3, float(args_cli.realtime_factor))
    wall_t0 = time.perf_counter()
    print(
        f"[INFO] Speed mode: {speed_mode}"
        + (f" (target RTF={rtf_target:.2f})" if speed_mode == "realtime" else " (unthrottled)")
    )
    demo_push_interval_steps = int(max(1, round(max(0.2, args_cli.demo_push_interval_sec) / max(step_dt, 1.0e-6))))
    demo_push_duration_steps = int(max(1, round(max(0.02, args_cli.demo_push_duration_sec) / max(step_dt, 1.0e-6))))
    demo_push_mag = float(max(0.0, args_cli.demo_push_lin_vel))
    demo_push_axis_idx = 0 if str(args_cli.demo_push_axis).strip().lower() == "x" else 1
    demo_push_active_left = 0
    demo_push_next_step = demo_push_interval_steps
    demo_push_dir = 1.0
    if bool(args_cli.demo_push_enable) and demo_push_mag > 0.0:
        axis_label = "x" if demo_push_axis_idx == 0 else "y"
        print(
            "[INFO] Disturbance demo: "
            f"enabled axis={axis_label} vel={demo_push_mag:.2f}m/s "
            f"every={args_cli.demo_push_interval_sec:.2f}s for {args_cli.demo_push_duration_sec:.2f}s"
        )
    cmd_update_interval_steps = max(1, int(args_cli.cmd_update_interval_steps))
    cmd_slew_lin_step = float(max(1.0e-4, args_cli.cmd_slew_lin) * step_dt)
    cmd_slew_yaw_step = float(max(1.0e-4, args_cli.cmd_slew_yaw) * step_dt)
    stair_lin_cap = float(max(0.05, args_cli.stair_max_lin))
    stair_lat_cap = float(max(0.0, args_cli.stair_max_lat))
    stair_yaw_cap = float(max(0.10, args_cli.stair_rotate_yaw))
    grade_ledge_lin_cap = float(max(0.05, args_cli.grade_ledge_lin_max))
    grade_ledge_lat_cap = float(max(0.0, args_cli.grade_ledge_lat_max))
    grade_ledge_yaw_cap = float(max(0.10, args_cli.grade_ledge_yaw_max))
    grade_ledge_yaw_gate = float(max(0.05, args_cli.grade_ledge_yaw_gate))
    grade_ledge_gate_lin = float(max(0.05, min(grade_ledge_lin_cap, args_cli.grade_ledge_gate_lin)))
    grade_stuck_cmd_min = float(max(0.05, args_cli.grade_stuck_cmd_min))
    grade_stuck_progress_min = float(max(0.0, args_cli.grade_stuck_progress_min))
    grade_stuck_trigger_steps = int(max(2, args_cli.grade_stuck_trigger_steps))
    grade_stuck_recover_steps = int(max(2, args_cli.grade_stuck_recover_steps))
    grade_stuck_back_lin = float(max(-args_cli.max_lin, min(0.0, args_cli.grade_stuck_back_lin)))
    grade_stuck_recover_yaw = float(max(0.05, min(args_cli.max_yaw, abs(args_cli.grade_stuck_recover_yaw))))
    grade_stuck_cooldown_steps = int(max(0, args_cli.grade_stuck_cooldown_steps))
    print(
        "[INFO] Command filter: "
        f"update_every={cmd_update_interval_steps} steps "
        f"slew_lin={args_cli.cmd_slew_lin:.2f} m/s^2 "
        f"slew_yaw={args_cli.cmd_slew_yaw:.2f} rad/s^2"
    )
    print(
        "[INFO] Stair assist: "
        f"zone=({args_cli.stair_zone_center_x:.2f},{args_cli.stair_zone_center_y:.2f})"
        f"+/-({args_cli.stair_zone_half_x:.2f},{args_cli.stair_zone_half_y:.2f}) "
        f"vmax=({args_cli.stair_max_lin:.2f},{args_cli.stair_max_lat:.2f}) "
        f"yaw_gate={args_cli.stair_yaw_gate:.2f}"
    )
    grade_up_start_idx = int(args_cli.grade_up_start_wp) - 1
    grade_peak_idx = int(args_cli.grade_peak_wp) - 1
    grade_down_idx = int(args_cli.grade_down_wp) - 1
    grade_path_ok = (
        args_cli.control_mode == "waypoint"
        and 0 <= grade_up_start_idx < len(waypoints)
        and 0 <= grade_peak_idx < len(waypoints)
        and 0 <= grade_down_idx < len(waypoints)
        and grade_up_start_idx < grade_peak_idx < grade_down_idx
    )
    grade_assist_ok = (
        bool(args_cli.grade_center_assist)
        and grade_path_ok
    )
    if grade_assist_ok:
        print(
            "[INFO] Grade center assist: on "
            f"({grade_up_start_idx+1}->{grade_peak_idx+1}->{grade_down_idx+1}) "
            f"vmax={args_cli.grade_max_lin:.2f} cte_k={args_cli.grade_center_k:.2f} "
            f"avoid_off(preview={bool(args_cli.grade_disable_preview_avoid)},near={bool(args_cli.grade_disable_near_avoid)})"
        )
    elif bool(args_cli.grade_center_assist) and args_cli.control_mode == "waypoint":
        print("[WARN] Grade center assist requested, but waypoint indices are invalid. Disabled.")
    if bool(args_cli.grade_ledge_guard) and grade_path_ok:
        print(
            "[INFO] Grade ledge guard: on "
            f"({grade_up_start_idx+1}->{grade_peak_idx+1}) "
            f"corridor_half_w={args_cli.grade_ledge_corridor_half_w:.2f} "
            f"caps=({grade_ledge_lin_cap:.2f},{grade_ledge_lat_cap:.2f},{grade_ledge_yaw_cap:.2f}) "
            f"yaw_gate={grade_ledge_yaw_gate:.2f}"
        )
    elif bool(args_cli.grade_ledge_guard) and args_cli.control_mode == "waypoint":
        print("[WARN] Grade ledge guard requested, but waypoint indices are invalid. Disabled.")
    if bool(args_cli.grade_stuck_recovery) and grade_path_ok:
        print(
            "[INFO] Grade stuck recovery: on "
            f"(cmd_min={grade_stuck_cmd_min:.2f}, prog_min={grade_stuck_progress_min:.4f}m/step, "
            f"trigger={grade_stuck_trigger_steps} steps, recover={grade_stuck_recover_steps} steps, "
            f"back={grade_stuck_back_lin:.2f}, yaw={grade_stuck_recover_yaw:.2f})"
        )
    elif bool(args_cli.grade_stuck_recovery) and args_cli.control_mode == "waypoint":
        print("[WARN] Grade stuck recovery requested, but waypoint indices are invalid. Disabled.")
    nav_planner = None
    nav_path: List[Tuple[float, float]] = []
    nav_goal_idx = -1
    if args_cli.control_mode == "waypoint" and args_cli.planner_mode == "nav2_like":
        usd_for_plan = str(getattr(env_cfg.scene.terrain, "usd_path", args_cli.usd))
        nav_planner, nav_obs_count = build_planner_from_usda(
            usd_path=usd_for_plan,
            waypoints=waypoints,
            resolution=float(max(0.10, args_cli.plan_resolution)),
            inflation=float(max(0.0, args_cli.plan_inflation)),
            padding=float(max(1.0, args_cli.plan_padding)),
        )
        print(
            "[INFO] Planner mode: nav2_like "
            f"(grid={nav_planner.width}x{nav_planner.height} @ {nav_planner.resolution:.2f}m, "
            f"static_obs={nav_obs_count})"
        )
    elif args_cli.control_mode == "waypoint":
        print("[INFO] Planner mode: legacy")

    wp_idx = start_wp_idx if args_cli.control_mode == "waypoint" else 0
    step = 0
    pipe_seen_last = False
    episode_count = 0
    no_pipe_counter = 0
    scan_sign = 1.0
    avoid_active_last = False
    avoid_latch_left = 0
    avoid_latch_yaw = 0.0
    avoid_latch_lat = 0.0
    preview_latch_left = 0
    preview_latch_yaw = 0.0
    preview_latch_lat = 0.0
    grade_center_latched = False
    grade_stuck_counter = 0
    grade_stuck_recover_left = 0
    grade_stuck_cooldown_left = 0
    grade_prev_dist = None
    cmd_target_b = torch.zeros((base_env.num_envs, 3), device=env.device, dtype=torch.float32)
    cmd_live_b = torch.zeros((base_env.num_envs, 3), device=env.device, dtype=torch.float32)

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                pos_w = robot.data.root_pos_w[:, :3]
                cmd_des = torch.zeros((base_env.num_envs, 3), device=env.device, dtype=torch.float32)
                pipe_cx = 0.0
                pipe_depth = float("inf")
                pipe_pixels = 0
                avoid_active = False
                avoid_depth = float("inf")
                avoid_bias = 0.0
                avoid_mode = "none"
                yaw_err_dbg = 0.0
                rotate_only_dbg = False
                stair_zone_dbg = False
                stair_align_dbg = False
                ledge_guard_dbg = False
                ledge_guard_active = False
                stuck_recover_dbg = False
                stair_zone_active = False
                peak_zone_active = False
                peak_rotate_freeze = False
                grade_center_active = False
                grade_leg_active = False
                grade_leg_dbg = "none"
                grade_cte_dbg = 0.0
                grade_cte_abs = 0.0
                grade_progress_dbg = 0.0
                dist_now_dbg = float("inf")
                suppress_policy = False
                yaw_err_vec = torch.zeros((base_env.num_envs,), device=env.device, dtype=torch.float32)
                stair_mask = torch.zeros((base_env.num_envs,), device=env.device, dtype=torch.bool)

                if args_cli.control_mode == "waypoint":
                    yaw = _quat_wxyz_to_yaw(robot.data.root_quat_w)
                    tx, ty = waypoints[wp_idx]
                    dx = tx - pos_w[:, 0]
                    dy = ty - pos_w[:, 1]
                    dist = torch.sqrt(dx * dx + dy * dy)

                    if float(dist[0].item()) < args_cli.goal_tolerance and wp_idx < len(waypoints) - 1:
                        wp_idx += 1
                        tx, ty = waypoints[wp_idx]
                        dx = tx - pos_w[:, 0]
                        dy = ty - pos_w[:, 1]
                        dist = torch.sqrt(dx * dx + dy * dy)
                    dist_now_dbg = float(dist[0].item())

                    if args_cli.planner_mode == "nav2_like" and nav_planner is not None:
                        pos_x = float(pos_w[0, 0].item())
                        pos_y = float(pos_w[0, 1].item())
                        yaw_now = float(yaw[0].item())

                        nav_planner.decay_dynamic()
                        dyn_hits = 0
                        if bool(args_cli.planner_dynamic_obstacles):
                            try:
                                cam = base_env.scene.sensors["front_depth_camera"]
                                depth_now = cam.data.output.get("distance_to_camera", None)
                            except Exception:
                                depth_now = None
                            if depth_now is not None:
                                dyn_hits = inject_dynamic_obstacles_from_depth(
                                    planner=nav_planner,
                                    depth=depth_now,
                                    pos_xy=(pos_x, pos_y),
                                    yaw=yaw_now,
                                    hfov_deg=float(args_cli.plan_depth_hfov_deg),
                                    max_depth=float(max(0.8, args_cli.plan_dynamic_depth_max)),
                                    ttl_steps=int(max(1, args_cli.plan_dynamic_ttl_steps)),
                                    obstacle_radius=float(max(0.1, args_cli.plan_dynamic_radius)),
                                )

                        replan_now = (
                            (step % max(1, int(args_cli.plan_replan_steps)) == 0)
                            or (not nav_path)
                            or (nav_goal_idx != wp_idx)
                        )
                        if replan_now:
                            nav_goal_idx = wp_idx
                            nav_path = nav_planner.plan((pos_x, pos_y), (tx, ty))
                            if not nav_path:
                                nav_path = [(tx, ty)]
                            if args_cli.debug and step % max(1, args_cli.debug_every) == 0:
                                print(
                                    f"[PLAN] wp={wp_idx+1}/{len(waypoints)} "
                                    f"path_nodes={len(nav_path)} dyn_cells={len(nav_planner.dynamic_occ_ttl)} dyn_hits={dyn_hits}"
                                )

                        tgt = path_lookahead_target(
                            nav_path,
                            (pos_x, pos_y),
                            lookahead=float(max(0.3, args_cli.plan_lookahead)),
                        )
                        if tgt is None:
                            tgt = (tx, ty)

                        tdx = torch.tensor([float(tgt[0] - pos_x)], device=env.device, dtype=torch.float32)
                        tdy = torch.tensor([float(tgt[1] - pos_y)], device=env.device, dtype=torch.float32)
                        tdist = torch.sqrt(tdx * tdx + tdy * tdy)

                        desired_heading = torch.atan2(tdy, tdx)
                        yaw_err = desired_heading - yaw
                        yaw_err = torch.atan2(torch.sin(yaw_err), torch.cos(yaw_err))
                        yaw_err_vec = yaw_err
                        yaw_err_dbg = float(yaw_err[0].item())
                        wyaw = torch.clamp(args_cli.k_yaw * yaw_err, -args_cli.max_yaw, args_cli.max_yaw)

                        # In nav2-like mode, direction follows local lookahead, but speed follows
                        # distance to current waypoint (not tiny lookahead segment) to keep pace high.
                        speed = torch.clamp(args_cli.k_lin * dist, 0.0, args_cli.max_lin)
                        vwx = speed * tdx / (tdist + 1.0e-6)
                        vwy = speed * tdy / (tdist + 1.0e-6)

                        cy = torch.cos(yaw)
                        sy = torch.sin(yaw)
                        vbx = cy * vwx + sy * vwy
                        vby = -sy * vwx + cy * vwy

                        if bool(args_cli.waypoint_raw_cmd):
                            rotate_only_dbg = False
                            cmd_des[:, 0] = torch.clamp(vbx, -args_cli.max_lin, args_cli.max_lin)
                            cmd_des[:, 1] = torch.clamp(vby, -args_cli.max_lat, args_cli.max_lat)
                            cmd_des[:, 2] = torch.clamp(wyaw, -args_cli.max_yaw, args_cli.max_yaw)
                            cmd_des, rotate_only_dbg = _apply_raw_yaw_guard(cmd_des, yaw_err_vec)
                        else:
                            rotate_only = torch.abs(yaw_err) > float(max(0.2, args_cli.plan_rotate_only_yaw))
                            rotate_only_dbg = bool(rotate_only[0].item())
                            cmd_des[:, 0] = torch.where(
                                rotate_only,
                                torch.zeros_like(vbx),
                                torch.clamp(vbx, -args_cli.max_lin, args_cli.max_lin),
                            )
                            cmd_des[:, 1] = torch.where(
                                rotate_only,
                                torch.zeros_like(vby),
                                torch.clamp(vby, -args_cli.max_lat, args_cli.max_lat),
                            )
                            cmd_des[:, 2] = torch.clamp(wyaw, -args_cli.max_yaw, args_cli.max_yaw)
                    else:
                        speed = torch.clamp(args_cli.k_lin * dist, 0.0, args_cli.max_lin)
                        vwx = speed * dx / (dist + 1.0e-6)
                        vwy = speed * dy / (dist + 1.0e-6)

                        cy = torch.cos(yaw)
                        sy = torch.sin(yaw)
                        vbx = cy * vwx + sy * vwy
                        vby = -sy * vwx + cy * vwy

                        desired_heading = torch.atan2(dy, dx)
                        yaw_err = desired_heading - yaw
                        yaw_err = torch.atan2(torch.sin(yaw_err), torch.cos(yaw_err))
                        yaw_err_vec = yaw_err
                        yaw_err_dbg = float(yaw_err[0].item())
                        wyaw = torch.clamp(args_cli.k_yaw * yaw_err, -args_cli.max_yaw, args_cli.max_yaw)

                        if bool(args_cli.waypoint_raw_cmd):
                            rotate_only_dbg = False
                            cmd_des[:, 0] = torch.clamp(vbx, -args_cli.max_lin, args_cli.max_lin)
                            cmd_des[:, 1] = torch.clamp(vby, -args_cli.max_lat, args_cli.max_lat)
                            cmd_des[:, 2] = torch.clamp(wyaw, -args_cli.max_yaw, args_cli.max_yaw)
                            cmd_des, rotate_only_dbg = _apply_raw_yaw_guard(cmd_des, yaw_err_vec)
                        else:
                            # Stable waypoint command shaping:
                            # 1) rotate in place when heading error is large,
                            # 2) then move forward with heading-aligned speed.
                            heading_align = torch.clamp(torch.cos(yaw_err), 0.0, 1.0)
                            rotate_only = torch.abs(yaw_err) > 0.55
                            rotate_only_dbg = bool(rotate_only[0].item())
                            lin_scale = torch.where(rotate_only, torch.zeros_like(heading_align), heading_align)
                            cmd_des[:, 0] = torch.clamp(vbx * lin_scale, -args_cli.max_lin, args_cli.max_lin)
                            # Legacy mode keeps lateral command disabled by default.
                            cmd_des[:, 1] = 0.0
                            cmd_des[:, 2] = torch.where(
                                rotate_only,
                                torch.clamp(wyaw, -0.80, 0.80),
                                torch.clamp(wyaw, -0.90, 0.90),
                            )
                    # Stair-zone assist: reduce command aggressiveness on stairs and force
                    # heading alignment before stepping up/down to reduce toe catches.
                    stair_mask = (
                        (torch.abs(pos_w[:, 0] - float(args_cli.stair_zone_center_x)) <= float(args_cli.stair_zone_half_x))
                        & (torch.abs(pos_w[:, 1] - float(args_cli.stair_zone_center_y)) <= float(args_cli.stair_zone_half_y))
                    )
                    if bool(torch.any(stair_mask).item()):
                        stair_zone_active = True
                        stair_zone_dbg = bool(stair_mask[0].item())
                        if bool(args_cli.stair_motion_constraints):
                            cmd_des[stair_mask, 0] = torch.clamp(
                                cmd_des[stair_mask, 0],
                                -0.05,
                                stair_lin_cap,
                            )
                            cmd_des[stair_mask, 1] = torch.clamp(
                                cmd_des[stair_mask, 1],
                                -stair_lat_cap,
                                stair_lat_cap,
                            )
                            align_mask = stair_mask & (
                                torch.abs(yaw_err_vec) > float(max(0.05, args_cli.stair_yaw_gate))
                            )
                            if bool(torch.any(align_mask).item()):
                                stair_align_dbg = bool(align_mask[0].item())
                                if bool(args_cli.stair_keep_progress):
                                    stair_prog_min = float(max(0.0, min(stair_lin_cap, args_cli.stair_progress_min_lin)))
                                    cmd_des[align_mask, 0] = torch.clamp(
                                        cmd_des[align_mask, 0],
                                        stair_prog_min,
                                        stair_lin_cap,
                                    )
                                    cmd_des[align_mask, 1] = 0.0
                                else:
                                    cmd_des[align_mask, 0] = 0.0
                                    cmd_des[align_mask, 1] = 0.0
                                cmd_des[align_mask, 2] = torch.clamp(
                                    cmd_des[align_mask, 2],
                                    -stair_yaw_cap,
                                    stair_yaw_cap,
                                )
                                if stair_align_dbg:
                                    rotate_only_dbg = True

                    # Grade ledge guard:
                    # While approaching uphill stepped grade (wp5->wp6), suppress
                    # lateral/yaw jitter to reduce foot-edge catches on risers.
                    if bool(args_cli.grade_ledge_guard) and grade_path_ok and wp_idx == grade_peak_idx:
                        seg_ax, seg_ay = waypoints[grade_up_start_idx]
                        seg_bx, seg_by = waypoints[grade_peak_idx]
                        sx = float(seg_bx - seg_ax)
                        sy = float(seg_by - seg_ay)
                        l2 = max(1.0e-9, sx * sx + sy * sy)
                        ll = math.sqrt(l2)
                        ux = sx / ll
                        uy = sy / ll
                        nx = -uy
                        ny = ux
                        rx = pos_w[:, 0] - float(seg_ax)
                        ry = pos_w[:, 1] - float(seg_ay)
                        t = torch.clamp((rx * sx + ry * sy) / l2, 0.0, 1.0)
                        cx = float(seg_ax) + t * sx
                        cy = float(seg_ay) + t * sy
                        cte = (pos_w[:, 0] - cx) * nx + (pos_w[:, 1] - cy) * ny
                        # Apply ledge guard only on uphill approach (before reaching the peak end).
                        # Without this, guard can stay active after passing the peak and keep
                        # forcing low forward command with weak yaw, causing local orbiting.
                        guard_mask = (
                            (torch.abs(cte) <= float(max(0.2, args_cli.grade_ledge_corridor_half_w)))
                            & (t <= 0.98)
                        )
                        if bool(torch.any(guard_mask).item()):
                            ledge_guard_active = True
                            ledge_guard_dbg = bool(guard_mask[0].item())
                            cmd_des[guard_mask, 0] = torch.clamp(cmd_des[guard_mask, 0], -0.02, grade_ledge_lin_cap)
                            cmd_des[guard_mask, 1] = torch.clamp(cmd_des[guard_mask, 1], -grade_ledge_lat_cap, grade_ledge_lat_cap)
                            cmd_des[guard_mask, 2] = torch.clamp(cmd_des[guard_mask, 2], -grade_ledge_yaw_cap, grade_ledge_yaw_cap)
                            yaw_gate_mask = guard_mask & (torch.abs(yaw_err_vec) > grade_ledge_yaw_gate)
                            if bool(torch.any(yaw_gate_mask).item()):
                                cmd_des[yaw_gate_mask, 0] = torch.clamp(cmd_des[yaw_gate_mask, 0], 0.0, grade_ledge_gate_lin)
                                cmd_des[yaw_gate_mask, 1] = 0.0
                                # If heading error is very large, use rotate-in-place behavior
                                # instead of creeping forward into repeated leg catches.
                                severe_turn_mask = yaw_gate_mask & (
                                    torch.abs(yaw_err_vec) > float(max(0.90, grade_ledge_yaw_gate + 0.45))
                                )
                                if bool(torch.any(severe_turn_mask).item()):
                                    severe_yaw_cap = float(min(args_cli.max_yaw, max(grade_ledge_yaw_cap, 0.55)))
                                    cmd_des[severe_turn_mask, 0] = 0.0
                                    cmd_des[severe_turn_mask, 2] = torch.clamp(
                                        cmd_des[severe_turn_mask, 2],
                                        -severe_yaw_cap,
                                        severe_yaw_cap,
                                    )

                    # Grade centerline assist:
                    # On 5->6 (uphill) and 6->7 (downhill), force centerline tracking
                    # to prevent edge drift on narrow stepped terrain.
                    if grade_assist_ok:
                        seg_ax = seg_ay = seg_bx = seg_by = None
                        dist_now = float(dist[0].item())
                        # Near the summit target, release centerline forcing and let
                        # waypoint convergence dominate. This avoids late lateral overshoot.
                        grade_peak_release_dist = float(max(args_cli.goal_tolerance, args_cli.grade_peak_release_dist))
                        if wp_idx == grade_peak_idx and dist_now > grade_peak_release_dist:
                            seg_ax, seg_ay = waypoints[grade_up_start_idx]
                            seg_bx, seg_by = waypoints[grade_peak_idx]
                            grade_leg_dbg = "up"
                        elif wp_idx == grade_peak_idx:
                            grade_leg_dbg = "peak"
                        elif wp_idx == grade_down_idx:
                            seg_ax, seg_ay = waypoints[grade_peak_idx]
                            seg_bx, seg_by = waypoints[grade_down_idx]
                            grade_leg_dbg = "down"
                        if seg_ax is not None and seg_bx is not None:
                            grade_leg_active = True
                            px = float(pos_w[0, 0].item())
                            py = float(pos_w[0, 1].item())
                            cte_preview, _, _, _, _, _, _, _ = _project_to_segment(
                                px=px,
                                py=py,
                                ax=float(seg_ax),
                                ay=float(seg_ay),
                                bx=float(seg_bx),
                                by=float(seg_by),
                            )
                            cte_engage = float(max(0.05, args_cli.grade_center_engage_cte))
                            cte_disengage = float(max(cte_engage + 0.05, args_cli.grade_center_disengage_cte))
                            cte_abs = abs(float(cte_preview))
                            grade_cte_abs = cte_abs
                            if grade_center_latched:
                                centerline_ok = cte_abs <= cte_disengage
                            else:
                                centerline_ok = cte_abs <= cte_engage
                            if not centerline_ok:
                                grade_center_latched = False
                                grade_leg_dbg = f"{grade_leg_dbg}_release"
                            else:
                                yaw_now = float(yaw[0].item())
                                center_k_eff = float(max(0.0, args_cli.grade_center_k))
                                center_max_eff = float(max(0.0, args_cli.grade_center_max))
                                # Near summit, keep center assist gentle and let path tracking dominate.
                                if wp_idx == grade_peak_idx:
                                    center_k_eff *= 0.60
                                    center_max_eff = min(center_max_eff, 0.14)
                                vbx_g, vby_g, wyaw_g, cte_g, yaw_err_g = _grade_centerline_cmd(
                                    px=px,
                                    py=py,
                                    yaw=yaw_now,
                                    ax=float(seg_ax),
                                    ay=float(seg_ay),
                                    bx=float(seg_bx),
                                    by=float(seg_by),
                                    dist_to_goal=dist_now,
                                    k_lin=float(args_cli.k_lin),
                                    max_lin=float(args_cli.max_lin),
                                    grade_max_lin=float(max(0.1, args_cli.grade_max_lin)),
                                    grade_center_k=center_k_eff,
                                    grade_center_max=center_max_eff,
                                    k_yaw=float(args_cli.k_yaw),
                                    max_yaw=float(args_cli.max_yaw),
                                )
                                grade_center_latched = True
                                grade_center_active = True
                                grade_cte_dbg = float(cte_g)
                                grade_cte_abs = abs(float(cte_g))
                                yaw_err_dbg = float(yaw_err_g)
                                rotate_only_dbg = bool(abs(yaw_err_g) > 0.70)
                                lat_cap_g = float(min(max(0.05, args_cli.max_lat), max(0.05, center_max_eff)))
                                cmd_des[:, 0] = float(max(-args_cli.max_lin, min(args_cli.max_lin, vbx_g)))
                                cmd_des[:, 1] = float(max(-lat_cap_g, min(lat_cap_g, vby_g)))
                                cmd_des[:, 2] = float(max(-args_cli.max_yaw, min(args_cli.max_yaw, wyaw_g)))
                        else:
                            grade_center_latched = False
                    else:
                        grade_center_latched = False

                    # Grade safety shaping:
                    # Even if centerline assist is released due high CTE, keep conservative
                    # speed caps on grade legs to avoid burst commands and side-slip.
                    if grade_assist_ok and grade_leg_active:
                        grade_lin_cap = float(max(0.10, min(args_cli.max_lin, args_cli.grade_max_lin)))
                        # Enforce uphill-specific forward speed cap.
                        if isinstance(grade_leg_dbg, str) and grade_leg_dbg.startswith("up"):
                            grade_lin_cap = min(grade_lin_cap, 1.30)
                        # CTE-aware speed shaping:
                        # when off-center on grade, reduce forward speed to let lateral
                        # correction recover centerline instead of drifting further out.
                        cte_slow_start = 0.25
                        cte_slow_full = 0.85
                        cte_ratio = (grade_cte_abs - cte_slow_start) / max(1.0e-6, (cte_slow_full - cte_slow_start))
                        cte_ratio = max(0.0, min(1.0, cte_ratio))
                        grade_lin_cap = max(0.20, grade_lin_cap * (1.0 - 0.65 * cte_ratio))
                        # Allow some lateral recovery room while preventing large side drift.
                        grade_lat_base = max(0.10, 1.5 * float(args_cli.grade_center_max))
                        grade_lat_cap = float(min(args_cli.max_lat, grade_lat_base + 0.25 * cte_ratio))
                        cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, grade_lin_cap)
                        cmd_des[:, 1] = torch.clamp(cmd_des[:, 1], -grade_lat_cap, grade_lat_cap)
                        grade_rotate_mask = torch.abs(yaw_err_vec) > float(max(0.2, args_cli.plan_rotate_only_yaw))
                        if bool(torch.any(grade_rotate_mask).item()):
                            rotate_only_dbg = bool(grade_rotate_mask[0].item()) or rotate_only_dbg
                            cmd_des[grade_rotate_mask, 0] = 0.0
                            cmd_des[grade_rotate_mask, 1] = 0.0

                    # Peak safety shaping: reduce aggressiveness near the summit so
                    # transition from uphill centerline to peak convergence stays stable.
                    peak_zone_dist = float(max(args_cli.goal_tolerance, args_cli.grade_peak_zone_dist))
                    peak_zone_active = bool((wp_idx == grade_peak_idx) and (float(dist[0].item()) <= peak_zone_dist))
                    if peak_zone_active and (not bool(args_cli.waypoint_raw_cmd)):
                        peak_lin_cap = float(max(0.10, min(args_cli.max_lin, args_cli.grade_peak_max_lin)))
                        peak_lat_cap = float(max(0.00, min(args_cli.max_lat, args_cli.grade_peak_max_lat)))
                        peak_yaw_cap = float(max(0.10, min(args_cli.max_yaw, args_cli.grade_peak_max_yaw)))
                        cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, peak_lin_cap)
                        cmd_des[:, 1] = torch.clamp(cmd_des[:, 1], -peak_lat_cap, peak_lat_cap)
                        cmd_des[:, 2] = torch.clamp(cmd_des[:, 2], -peak_yaw_cap, peak_yaw_cap)
                        peak_rotate_mask = torch.abs(yaw_err_vec) > float(max(0.2, args_cli.plan_rotate_only_yaw))
                        if bool(torch.any(peak_rotate_mask).item()):
                            peak_rotate_freeze = True
                            rotate_only_dbg = bool(peak_rotate_mask[0].item()) or rotate_only_dbg
                            cmd_des[peak_rotate_mask, 0] = 0.0
                            cmd_des[peak_rotate_mask, 1] = 0.0

                    if wp_idx == len(waypoints) - 1 and float(dist[0].item()) < args_cli.goal_tolerance:
                        cmd_des[:, :] = 0.0
                    elif args_cli.waypoint_obstacle_avoid:
                        nav2_like_active = bool(args_cli.planner_mode == "nav2_like" and nav_planner is not None)
                        if nav2_like_active:
                            # Nav2-like planner already performs local replanning.
                            # Keep depth override as emergency-only, otherwise speed gets over-clamped.
                            stop_depth_eff = min(args_cli.avoid_stop_depth, 1.15)
                            slow_depth_eff = min(args_cli.avoid_slow_depth, 2.10)
                            preview_stop_eff = min(args_cli.avoid_preview_stop_depth, 1.45)
                            preview_slow_eff = min(args_cli.avoid_preview_slow_depth, 1.95)
                            floor_stop_eff = min(args_cli.avoid_floor_stop_depth, 0.35)
                            floor_preview_eff = min(args_cli.avoid_floor_preview_depth, 0.60)
                            side_preview_eff = min(args_cli.avoid_side_depth, 1.45)
                            center_preview_eff = min(args_cli.avoid_center_preview_depth, 1.70)
                            avoid_release_eff = min(args_cli.avoid_release_depth, 2.50)
                            preview_release_eff = min(args_cli.avoid_preview_release_depth, 3.60)
                            avoid_latch_steps_eff = min(int(args_cli.avoid_latch_steps), 28)
                            preview_latch_steps_eff = min(int(args_cli.avoid_preview_latch_steps), 20)
                        else:
                            stop_depth_eff = args_cli.avoid_stop_depth
                            slow_depth_eff = args_cli.avoid_slow_depth
                            preview_stop_eff = args_cli.avoid_preview_stop_depth
                            preview_slow_eff = args_cli.avoid_preview_slow_depth
                            floor_stop_eff = args_cli.avoid_floor_stop_depth
                            floor_preview_eff = args_cli.avoid_floor_preview_depth
                            side_preview_eff = args_cli.avoid_side_depth
                            center_preview_eff = args_cli.avoid_center_preview_depth
                            avoid_release_eff = args_cli.avoid_release_depth
                            preview_release_eff = args_cli.avoid_preview_release_depth
                            avoid_latch_steps_eff = int(args_cli.avoid_latch_steps)
                            preview_latch_steps_eff = int(args_cli.avoid_preview_latch_steps)

                        cmd_pre_avoid = cmd_des.clone()
                        cmd_des, avoid_raw, avoid_depth, avoid_bias, avoid_yaw, avoid_mode = _waypoint_avoid_from_depth(
                            base_env=base_env,
                            cmd_in=cmd_des,
                            stop_depth=stop_depth_eff,
                            slow_depth=slow_depth_eff,
                            preview_stop_depth=preview_stop_eff,
                            preview_slow_depth=preview_slow_eff,
                            yaw_k=args_cli.avoid_yaw_k,
                            min_turn=args_cli.avoid_min_turn,
                            max_yaw=args_cli.max_yaw,
                            max_lat=args_cli.max_lat,
                            use_lateral=args_cli.avoid_lateral,
                            lat_k=args_cli.avoid_lat_k,
                            lat_max=args_cli.avoid_lat_max,
                            floor_stop_depth=floor_stop_eff,
                            floor_preview_depth=floor_preview_eff,
                            side_preview_depth=side_preview_eff,
                            center_preview_depth=center_preview_eff,
                            ignore_floor_for_near=bool(grade_center_active or stair_zone_active),
                        )
                        grade_suppress_avoid = bool(
                            grade_center_active
                            and (
                                (avoid_mode == "preview" and bool(args_cli.grade_disable_preview_avoid))
                                or (avoid_mode == "near" and bool(args_cli.grade_disable_near_avoid))
                            )
                        )
                        if grade_suppress_avoid:
                            # On grade legs, depth avoid can react to terrain geometry and
                            # push the robot to edges. Keep grade-center command instead.
                            avoid_raw = False
                            avoid_active = False
                            avoid_mode = "grade_center"
                            avoid_latch_left = 0
                            avoid_latch_yaw = 0.0
                            avoid_latch_lat = 0.0
                            preview_latch_left = 0
                            preview_latch_yaw = 0.0
                            preview_latch_lat = 0.0
                            # Restore pre-avoid command (already grade/path shaped) without
                            # recomputing a second centerline command.
                            cmd_des[:] = cmd_pre_avoid
                        peak_zone_dist = float(max(args_cli.goal_tolerance, args_cli.grade_peak_zone_dist))
                        peak_zone_active = bool((wp_idx == grade_peak_idx) and (float(dist[0].item()) <= peak_zone_dist))
                        peak_suppress_avoid = bool(
                            peak_zone_active
                            and (
                                (avoid_mode == "preview" and bool(args_cli.grade_peak_disable_preview_avoid))
                                or (avoid_mode == "near" and avoid_depth > float(args_cli.grade_peak_near_emergency_depth))
                            )
                        )
                        if peak_suppress_avoid:
                            # At the summit transition, preview/weak-near avoid often reacts to
                            # the terrain itself. Keep only true emergency near-avoid.
                            avoid_raw = False
                            avoid_active = False
                            avoid_mode = "peak_relax"
                            avoid_latch_left = 0
                            avoid_latch_yaw = 0.0
                            avoid_latch_lat = 0.0
                            preview_latch_left = 0
                            preview_latch_yaw = 0.0
                            preview_latch_lat = 0.0
                            cmd_des[:] = cmd_pre_avoid
                            peak_lin_cap = float(max(0.10, min(args_cli.max_lin, args_cli.grade_peak_max_lin)))
                            peak_lat_cap = float(max(0.00, min(args_cli.max_lat, args_cli.grade_peak_max_lat)))
                            peak_yaw_cap = float(max(0.10, min(args_cli.max_yaw, args_cli.grade_peak_max_yaw)))
                            cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, peak_lin_cap)
                            cmd_des[:, 1] = torch.clamp(cmd_des[:, 1], -peak_lat_cap, peak_lat_cap)
                            cmd_des[:, 2] = torch.clamp(cmd_des[:, 2], -peak_yaw_cap, peak_yaw_cap)
                            peak_rotate_mask = torch.abs(yaw_err_vec) > float(max(0.2, args_cli.plan_rotate_only_yaw))
                            if bool(torch.any(peak_rotate_mask).item()):
                                peak_rotate_freeze = True
                                rotate_only_dbg = bool(peak_rotate_mask[0].item()) or rotate_only_dbg
                                cmd_des[peak_rotate_mask, 0] = 0.0
                                cmd_des[peak_rotate_mask, 1] = 0.0
                        if stair_zone_active:
                            stair_relax_depth = float(max(0.20, args_cli.stair_near_relax_depth))
                            if avoid_mode == "preview" or (avoid_mode == "near" and avoid_depth > stair_relax_depth):
                                # Stair geometry frequently appears as low obstacle in depth preview/near bands.
                                # Keep stair-zone progression unless it is a true very-near emergency.
                                avoid_raw = False
                                avoid_active = False
                                avoid_mode = "stair_zone"
                                avoid_latch_left = 0
                                avoid_latch_yaw = 0.0
                                avoid_latch_lat = 0.0
                                preview_latch_left = 0
                                preview_latch_yaw = 0.0
                                preview_latch_lat = 0.0
                                cmd_des[:] = cmd_pre_avoid
                                if bool(args_cli.stair_keep_progress):
                                    stair_prog_min = float(max(0.0, min(stair_lin_cap, args_cli.stair_progress_min_lin)))
                                    cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], stair_prog_min, stair_lin_cap)
                                cmd_des[:, 1] = torch.clamp(cmd_des[:, 1], -stair_lat_cap, stair_lat_cap)
                                cmd_des[:, 2] = torch.clamp(cmd_des[:, 2], -stair_yaw_cap, stair_yaw_cap)
                        if avoid_raw and avoid_mode == "near":
                            preview_latch_left = 0
                            avoid_latch_left = max(avoid_latch_left, int(max(0, avoid_latch_steps_eff)))
                            if abs(avoid_yaw) > 1.0e-4:
                                avoid_latch_yaw = avoid_yaw
                            else:
                                avoid_latch_yaw = args_cli.avoid_min_turn if avoid_bias >= 0.0 else -args_cli.avoid_min_turn
                            avoid_latch_lat = (
                                float(max(-args_cli.avoid_lat_max, min(args_cli.avoid_lat_max, args_cli.avoid_lat_k * avoid_bias)))
                                if args_cli.avoid_lateral
                                else 0.0
                            )
                            avoid_active = True
                        elif avoid_raw and avoid_mode == "preview":
                            avoid_latch_left = 0
                            preview_latch_left = max(preview_latch_left, int(max(0, preview_latch_steps_eff)))
                            preview_latch_yaw = avoid_yaw if abs(avoid_yaw) > 1.0e-4 else (0.25 if avoid_bias >= 0.0 else -0.25)
                            preview_latch_lat = (
                                float(
                                    max(
                                        -args_cli.avoid_lat_max,
                                        min(args_cli.avoid_lat_max, 0.8 * args_cli.avoid_lat_k * avoid_bias),
                                    )
                                )
                                if args_cli.avoid_lateral
                                else 0.0
                            )
                            avoid_active = True
                        else:
                            if avoid_raw:
                                avoid_active = True
                            # Hysteresis: near-avoid latch
                            if (not avoid_raw) and avoid_latch_left > 0 and avoid_depth < avoid_release_eff:
                                avoid_active = True
                                avoid_latch_left -= 1
                                cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, 0.20)
                                cmd_des[:, 1] = avoid_latch_lat if args_cli.avoid_lateral else 0.0
                                cmd_des[:, 2] = float(max(-args_cli.max_yaw, min(args_cli.max_yaw, avoid_latch_yaw)))
                            # Hysteresis: preview-avoid latch to prevent rapid toggle.
                            elif (not avoid_raw) and preview_latch_left > 0:
                                avoid_active = True
                                avoid_mode = "preview"
                                preview_latch_left -= 1
                                # If scene looks clear, decay latch faster; otherwise keep strong slowdown.
                                if avoid_depth > preview_release_eff:
                                    preview_latch_left = max(0, preview_latch_left - 2)
                                cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, 0.95)
                                cmd_des[:, 1] = preview_latch_lat if args_cli.avoid_lateral else 0.0
                                cmd_des[:, 2] = float(max(-args_cli.max_yaw, min(args_cli.max_yaw, preview_latch_yaw)))
                            elif not avoid_raw:
                                avoid_active = False
                                avoid_latch_left = 0
                                avoid_latch_yaw = 0.0
                                avoid_latch_lat = 0.0
                                preview_latch_left = 0
                                preview_latch_yaw = 0.0
                                preview_latch_lat = 0.0
                        if avoid_active != avoid_active_last:
                            print(
                                f"[AVOID] active={avoid_active} depth={avoid_depth:.2f}m "
                                f"bias={avoid_bias:.2f} mode={avoid_mode} latch={avoid_latch_left}/{preview_latch_left} "
                                f"cmd=({float(cmd_des[0,0].item()):.2f},{float(cmd_des[0,1].item()):.2f},{float(cmd_des[0,2].item()):.2f})"
                            )
                            avoid_active_last = avoid_active

                    # Uphill hard speed cap (independent of grade assist enable/disable):
                    # On the uphill segment (8->9 by default), clamp forward command to keep
                    # gait stable on ramps even when running raw waypoint command mode.
                    if grade_path_ok:
                        grade_peak_release_dist = float(max(args_cli.goal_tolerance, args_cli.grade_peak_release_dist))
                        on_uphill_leg = bool(
                            (wp_idx == grade_up_start_idx)
                            or (wp_idx == grade_peak_idx and float(dist[0].item()) > grade_peak_release_dist)
                        )
                        if on_uphill_leg:
                            cmd_des[:, 0] = torch.clamp(cmd_des[:, 0], -0.05, 1.30)

                    # Grade stuck recovery:
                    # If we keep commanding forward near uphill peak approach but
                    # waypoint distance barely decreases, briefly back off + yaw to
                    # unhook legs from step edges before retrying.
                    if bool(args_cli.grade_stuck_recovery) and grade_path_ok:
                        on_peak_wp = (wp_idx == grade_peak_idx)
                        monitor_zone = bool(on_peak_wp and (ledge_guard_active or peak_zone_active or grade_leg_active))
                        if on_peak_wp and math.isfinite(dist_now_dbg):
                            progress_step = 0.0 if grade_prev_dist is None else (grade_prev_dist - dist_now_dbg)
                            grade_progress_dbg = float(progress_step)
                            grade_prev_dist = dist_now_dbg
                        else:
                            progress_step = 0.0
                            grade_progress_dbg = 0.0
                            grade_prev_dist = None
                            grade_stuck_counter = 0
                            grade_stuck_recover_left = 0
                            grade_stuck_cooldown_left = 0

                        if monitor_zone and grade_stuck_recover_left <= 0:
                            if grade_stuck_cooldown_left > 0:
                                grade_stuck_cooldown_left -= 1
                            else:
                                cmd_fwd_probe = float(cmd_des[0, 0].item())
                                pushing_forward = cmd_fwd_probe >= grade_stuck_cmd_min
                                low_progress = progress_step <= grade_stuck_progress_min
                                if pushing_forward and low_progress:
                                    grade_stuck_counter += 1
                                else:
                                    grade_stuck_counter = max(0, grade_stuck_counter - 1)

                                if grade_stuck_counter >= grade_stuck_trigger_steps:
                                    grade_stuck_counter = 0
                                    grade_stuck_recover_left = grade_stuck_recover_steps
                                    grade_stuck_cooldown_left = grade_stuck_cooldown_steps
                                    print(
                                        "[RECOVER] grade_stuck start "
                                        f"wp={wp_idx+1}/{len(waypoints)} dist={dist_now_dbg:.2f} "
                                        f"progress={progress_step:.4f} cmd_fwd={cmd_fwd_probe:.2f}"
                                    )
                        elif grade_stuck_recover_left <= 0:
                            grade_stuck_counter = 0
                        if grade_stuck_recover_left > 0:
                            grade_stuck_recover_left -= 1
                            stuck_recover_dbg = True
                            yaw_sign = 1.0 if yaw_err_dbg >= 0.0 else -1.0
                            cmd_des[:, 0] = grade_stuck_back_lin
                            cmd_des[:, 1] = 0.0
                            cmd_des[:, 2] = yaw_sign * grade_stuck_recover_yaw
                            avoid_active = False
                            avoid_mode = "stuck_recover"
                            avoid_latch_left = 0
                            avoid_latch_yaw = 0.0
                            avoid_latch_lat = 0.0
                            preview_latch_left = 0
                            preview_latch_yaw = 0.0
                            preview_latch_lat = 0.0
                else:
                    cmd_des, pipe_seen, pipe_cx, pipe_depth, pipe_pixels = _pipe_cmd_from_camera(
                        base_env=base_env,
                        min_pixels=args_cli.pipe_min_pixels,
                        target_depth=args_cli.pipe_target_depth,
                        depth_k=args_cli.pipe_depth_k,
                        yaw_k=args_cli.pipe_yaw_k,
                        search_lin=args_cli.search_lin,
                        search_yaw=args_cli.search_yaw,
                        max_lin=args_cli.max_lin,
                        max_yaw=args_cli.max_yaw,
                    )
                    if pipe_seen != pipe_seen_last:
                        pipe_seen_last = pipe_seen
                        print(
                            f"[PIPE] detected={pipe_seen} pixels={pipe_pixels} cx={pipe_cx:.3f} depth={pipe_depth:.2f}m "
                            f"cmd=({float(cmd_des[0,0].item()):.2f},{float(cmd_des[0,2].item()):.2f})"
                        )
                    if pipe_seen:
                        no_pipe_counter = 0
                    else:
                        no_pipe_counter += 1
                        # Anti-fall behavior:
                        # - First: hold stand briefly.
                        # - Then: resume very gentle scan+forward to search pipes.
                        cmd_des[:, :] = 0.0
                        if args_cli.safe_idle_no_pipe and no_pipe_counter <= args_cli.no_pipe_hold_steps:
                            suppress_policy = True
                        else:
                            if no_pipe_counter % max(1, args_cli.scan_flip_steps) == 0:
                                scan_sign *= -1.0
                            cmd_des[:, 2] = scan_sign * abs(args_cli.search_yaw)
                            cmd_des[:, 0] = args_cli.search_lin

                startup_hold = step < startup_hold_steps
                startup_ramp = (not startup_hold) and (step < (startup_hold_steps + startup_ramp_steps))
                startup_ramp_alpha = 1.0
                if startup_ramp and startup_ramp_steps > 0:
                    startup_ramp_alpha = float(step - startup_hold_steps + 1) / float(startup_ramp_steps)
                    startup_ramp_alpha = max(0.0, min(1.0, startup_ramp_alpha))
                if startup_hold:
                    cmd_des[:, :] = 0.0
                    cmd_target_b[:, :] = 0.0
                    cmd_live_b[:, :] = 0.0
                    suppress_policy = True
                else:
                    if args_cli.control_mode == "waypoint" and bool(args_cli.waypoint_raw_cmd):
                        # Raw goal-cmd mode: apply planner command directly without
                        # additional command hold/slew safety shaping.
                        cmd_target_b[:] = cmd_des
                        cmd_live_b[:] = cmd_des
                    else:
                        # Keep target command piecewise-constant and constrain per-step changes
                        # to better match train-time command smoothness.
                        force_target_update = bool(avoid_active or stair_zone_active or grade_center_active or peak_rotate_freeze)
                        if force_target_update:
                            # Reactive safety: bypass slew limiter during active avoidance.
                            cmd_target_b[:] = cmd_des
                            cmd_live_b[:] = cmd_des
                        elif step % cmd_update_interval_steps == 0:
                            cmd_target_b[:] = cmd_des

                        if not force_target_update:
                            cmd_delta = cmd_target_b - cmd_live_b
                            cmd_live_b[:, 0] += torch.clamp(cmd_delta[:, 0], -cmd_slew_lin_step, cmd_slew_lin_step)
                            cmd_live_b[:, 1] += torch.clamp(cmd_delta[:, 1], -cmd_slew_lin_step, cmd_slew_lin_step)
                            cmd_live_b[:, 2] += torch.clamp(cmd_delta[:, 2], -cmd_slew_yaw_step, cmd_slew_yaw_step)
                        if stair_zone_active:
                            # In stair zone, hard-cap both target/live command so pre-zone high-speed
                            # commands cannot leak through due to command hold/slew timing.
                            cmd_target_b[stair_mask, 0] = torch.clamp(cmd_target_b[stair_mask, 0], -0.03, stair_lin_cap)
                            cmd_target_b[stair_mask, 1] = torch.clamp(cmd_target_b[stair_mask, 1], -stair_lat_cap, stair_lat_cap)
                            cmd_target_b[stair_mask, 2] = torch.clamp(cmd_target_b[stair_mask, 2], -stair_yaw_cap, stair_yaw_cap)
                            cmd_live_b[stair_mask, 0] = torch.clamp(cmd_live_b[stair_mask, 0], -0.03, stair_lin_cap)
                            cmd_live_b[stair_mask, 1] = torch.clamp(cmd_live_b[stair_mask, 1], -stair_lat_cap, stair_lat_cap)
                            cmd_live_b[stair_mask, 2] = torch.clamp(cmd_live_b[stair_mask, 2], -stair_yaw_cap, stair_yaw_cap)

                cmd = cmd_live_b if not startup_hold else cmd_target_b
                # Global hard safety clamp: enforce absolute command bounds after
                # all planners/guards/recovery logic so no branch can exceed limits.
                cmd[:, 0] = torch.clamp(cmd[:, 0], -args_cli.max_lin, args_cli.max_lin)
                cmd[:, 1] = torch.clamp(cmd[:, 1], -args_cli.max_lat, args_cli.max_lat)
                cmd[:, 2] = torch.clamp(cmd[:, 2], -args_cli.max_yaw, args_cli.max_yaw)
                if startup_ramp and (not avoid_active):
                    cmd[:, 0] *= startup_ramp_alpha
                    cmd[:, 1] *= startup_ramp_alpha
                    cmd[:, 2] *= startup_ramp_alpha

                cmd_term.vel_command_b[:] = cmd

                # Optional disturbance demo: inject short root-velocity impulses and
                # show recovery behavior from the same policy/controller.
                if bool(args_cli.demo_push_enable) and demo_push_mag > 0.0 and (not startup_hold):
                    if demo_push_active_left <= 0 and step >= demo_push_next_step:
                        if bool(args_cli.demo_push_random_dir):
                            demo_push_dir = -1.0 if bool(torch.rand(1).item() < 0.5) else 1.0
                        else:
                            demo_push_dir = 1.0
                        demo_push_active_left = demo_push_duration_steps
                        demo_push_next_step = step + demo_push_interval_steps
                        axis_lbl = "x" if demo_push_axis_idx == 0 else "y"
                        print(
                            "[DISTURB] start "
                            f"step={step} axis={axis_lbl} dir={demo_push_dir:+.0f} "
                            f"vel={demo_push_mag:.2f}m/s dur={demo_push_duration_steps} steps"
                        )
                    if demo_push_active_left > 0:
                        root_vel = robot.data.root_state_w[:, 7:13].clone()
                        root_vel[:, demo_push_axis_idx] = demo_push_dir * demo_push_mag
                        robot.write_root_velocity_to_sim(root_vel)
                        demo_push_active_left -= 1

                obs_cmd_dbg = torch.full((3,), float("nan"), device=env.device, dtype=torch.float32)
                obs_tensor = None
                if isinstance(obs, torch.Tensor):
                    obs_tensor = obs
                elif isinstance(obs, dict):
                    maybe_policy = obs.get("policy", None)
                    if isinstance(maybe_policy, torch.Tensor):
                        obs_tensor = maybe_policy
                if isinstance(obs_tensor, torch.Tensor) and obs_tensor.ndim == 2 and obs_tensor.shape[1] >= 12:
                    obs_cmd_dbg = obs_tensor[0, 9:12]

                if suppress_policy:
                    actions = torch.zeros(
                        (base_env.num_envs, base_env.action_manager.total_action_dim),
                        device=env.device,
                        dtype=torch.float32,
                    )
                else:
                    actions = rough_policy(obs) * rough_action_gain
                obs, rew, dones, extras = env.step(actions)

                step += 1
                if speed_mode == "realtime":
                    sim_elapsed = step * step_dt
                    wall_elapsed = time.perf_counter() - wall_t0
                    target_wall_elapsed = sim_elapsed / rtf_target
                    sleep_dt = target_wall_elapsed - wall_elapsed
                    if sleep_dt > 0.0:
                        time.sleep(sleep_dt)
                done0 = bool(dones[0].item() > 0)
                if done0:
                    cmd_target_b[:, :] = 0.0
                    cmd_live_b[:, :] = 0.0
                    cmd_term.vel_command_b[:] = 0.0
                    avoid_latch_left = 0
                    avoid_latch_yaw = 0.0
                    avoid_latch_lat = 0.0
                    preview_latch_left = 0
                    preview_latch_yaw = 0.0
                    preview_latch_lat = 0.0
                    grade_stuck_counter = 0
                    grade_stuck_recover_left = 0
                    grade_stuck_cooldown_left = 0
                    grade_prev_dist = None
                    episode_count += 1
                    tm = base_env.termination_manager
                    fired = []
                    for name in tm.active_terms:
                        try:
                            if bool(tm.get_term(name)[0].item()):
                                fired.append(name)
                        except Exception:
                            pass
                    if not fired:
                        fired = ["(unknown)"]

                    q = robot.data.root_quat_w[0]
                    p = robot.data.root_pos_w[0]
                    lv = robot.data.root_lin_vel_b[0]
                    av = robot.data.root_ang_vel_b[0]
                    print(
                        "[RESET] "
                        f"episode={episode_count} step={step} reason={','.join(fired)} "
                        f"rew={float(rew[0].item()):.3f} "
                        f"pos=({float(p[0].item()):.2f},{float(p[1].item()):.2f},{float(p[2].item()):.2f}) "
                        f"quat=({float(q[0].item()):.3f},{float(q[1].item()):.3f},{float(q[2].item()):.3f},{float(q[3].item()):.3f}) "
                        f"lin_b=({float(lv[0].item()):.2f},{float(lv[1].item()):.2f},{float(lv[2].item()):.2f}) "
                        f"ang_b=({float(av[0].item()):.2f},{float(av[1].item()):.2f},{float(av[2].item()):.2f}) "
                        f"cmd=({float(cmd[0,0].item()):.2f},{float(cmd[0,1].item()):.2f},{float(cmd[0,2].item()):.2f})"
                    )
                    if step < 200:
                        print("[RESET] early-reset detected. Spawn pose or initial command might be unstable.")
                else:
                    # Quick floor-penetration detector.
                    z_now = float(robot.data.root_pos_w[0, 2].item())
                    if z_now < -0.05:
                        print(
                            f"[WARN] root_z={z_now:.3f} below floor; potential floor penetration. "
                            f"cmd=({float(cmd[0,0].item()):.2f},{float(cmd[0,1].item()):.2f},{float(cmd[0,2].item()):.2f})"
                        )

                if args_cli.debug and step % max(1, args_cli.debug_every) == 0:
                    yaw_now = float(_quat_wxyz_to_yaw(robot.data.root_quat_w)[0].item())
                    pos_now = robot.data.root_pos_w[0]
                    lin_now = robot.data.root_lin_vel_b[0]
                    live_cmd = base_env.command_manager.get_command("base_velocity")[0]
                    obs_cmd_show = obs_cmd_dbg
                    if torch.isnan(obs_cmd_show).any():
                        obs_cmd_show = live_cmd
                    if args_cli.control_mode == "waypoint":
                        extra = (
                            f"wp={wp_idx+1}/{len(waypoints)} "
                            f"avoid={avoid_active} avoid_mode={avoid_mode} avoid_depth={avoid_depth:.2f} avoid_bias={avoid_bias:.2f} "
                            f"yaw_err={yaw_err_dbg:.2f} rotate_only={rotate_only_dbg} "
                            f"stair_zone={stair_zone_dbg} stair_align={stair_align_dbg} "
                            f"ledge_guard={ledge_guard_dbg} "
                            f"stuck_recover={stuck_recover_dbg} stuck_cnt={grade_stuck_counter} prog={grade_progress_dbg:.4f} "
                            f"grade_center={grade_center_active} grade_leg={grade_leg_dbg} grade_cte={grade_cte_dbg:.2f}"
                        )
                    else:
                        extra = (
                            f"pipe_detected={pipe_seen_last} pipe_pixels={pipe_pixels} "
                            f"pipe_cx={pipe_cx:.3f} pipe_depth={pipe_depth:.2f}"
                        )
                    print(
                        f"[STATUS] mode=rough {extra} "
                        f"pos=({float(pos_now[0].item()):.2f},{float(pos_now[1].item()):.2f},{float(pos_now[2].item()):.2f}) "
                        f"yaw={yaw_now:.2f} "
                        f"lin_b=({float(lin_now[0].item()):.2f},{float(lin_now[1].item()):.2f},{float(lin_now[2].item()):.2f}) "
                        f"cmd=({float(cmd[0,0].item()):.2f},{float(cmd[0,1].item()):.2f},{float(cmd[0,2].item()):.2f}) "
                        f"target_cmd=({float(cmd_target_b[0,0].item()):.2f},{float(cmd_target_b[0,1].item()):.2f},{float(cmd_target_b[0,2].item()):.2f}) "
                        f"live_cmd=({float(live_cmd[0].item()):.2f},{float(live_cmd[1].item()):.2f},{float(live_cmd[2].item()):.2f}) "
                        f"obs_cmd=({float(obs_cmd_show[0].item()):.2f},{float(obs_cmd_show[1].item()):.2f},{float(obs_cmd_show[2].item()):.2f}) "
                        f"rtf={(step * step_dt) / max(1.0e-6, (time.perf_counter() - wall_t0)):.2f}"
                    )

    except KeyboardInterrupt:
        print("[INFO] Stopped by user.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
