# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
Spot rough-terrain environment with height scanner + front depth camera sensor.

Notes:
- This file is additive and does not modify env_spot_default.py.
- Depth camera is kept as a scene sensor for obstacle avoidance modules.
- Policy observations remain height-scan based (no depth_features term).
"""

import copy
import numpy as np

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
import torch
from isaaclab.actuators import DelayedPDActuatorCfg, RemotizedPDActuatorCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand as IsaacUniformVelocityCommand
from isaaclab.envs import ViewerCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, TiledCameraCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.terrains.height_field import hf_terrains as hf_terrains_impl

import isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp as spot_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from isaaclab_assets.robots.spot import SPOT_CFG, joint_parameter_lookup


def random_pyramid_slope_terrain(_difficulty: float, cfg):
    """Generate pyramid slope terrain with random slope independent of curriculum difficulty."""
    slope = float(np.random.uniform(cfg.slope_range[0], cfg.slope_range[1]))
    cfg_local = copy.copy(cfg)
    cfg_local.slope_range = (slope, slope)
    # Difficulty no longer affects slope because min=max in slope_range.
    return hf_terrains_impl.pyramid_sloped_terrain(0.0, cfg_local)


@height_field_to_mesh
def directional_sloped_terrain(difficulty: float, cfg):
    """Generate factory-like one-direction ramp terrain (non-pyramid)."""
    slope = float(cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0]))
    inverted = bool(getattr(cfg, "inverted", False))

    width_pixels = max(2, int(cfg.size[0] / cfg.horizontal_scale))
    length_pixels = max(2, int(cfg.size[1] / cfg.horizontal_scale))

    # rise/run * run_length = total rise over the x-axis span
    total_rise = float(slope * cfg.size[0])
    height_max = float(total_rise / cfg.vertical_scale)

    # Add flat buffers at both ends to reduce edge falls at ramp boundaries.
    flat_len_m = float(getattr(cfg, "platform_width", 0.0) or 0.0)
    if flat_len_m <= 1.0e-6:
        flat_len_m = 1.2
    flat_px = max(1, int(flat_len_m / cfg.horizontal_scale))
    flat_px = min(flat_px, max(1, width_pixels // 3))
    ramp_span = max(1, width_pixels - 2 * flat_px)

    ramp = np.linspace(0.0, 1.0, ramp_span, dtype=np.float32)
    if inverted:
        ramp = 1.0 - ramp

    profile_1d = np.zeros((width_pixels,), dtype=np.float32)
    profile_1d[:flat_px] = ramp[0]
    profile_1d[flat_px : flat_px + ramp_span] = ramp
    profile_1d[flat_px + ramp_span :] = ramp[-1]
    profile = profile_1d.reshape(width_pixels, 1)
    hf_raw = height_max * profile * np.ones((1, length_pixels), dtype=np.float32)
    return np.rint(hf_raw).astype(np.int16)


def random_directional_slope_terrain(_difficulty: float, cfg):
    """Random one-direction slope independent of curriculum difficulty."""
    slope = float(np.random.uniform(cfg.slope_range[0], cfg.slope_range[1]))
    cfg_local = copy.copy(cfg)
    cfg_local.slope_range = (slope, slope)
    return directional_sloped_terrain(0.0, cfg_local)


def _get_slope_col_ids(env) -> torch.Tensor:
    """Resolve terrain-column ids belonging to slope_up/slope_down and cache them."""
    if hasattr(env, "_slope_col_ids_cache"):
        return env._slope_col_ids_cache

    terrain = env.scene.terrain
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if generator is None or not hasattr(generator, "sub_terrains"):
        env._slope_col_ids_cache = torch.empty((0,), dtype=torch.long, device=env.device)
        return env._slope_col_ids_cache

    sub_names = list(generator.sub_terrains.keys())
    proportions = torch.tensor([generator.sub_terrains[k].proportion for k in sub_names], dtype=torch.float32, device=env.device)
    proportions = proportions / torch.clamp(torch.sum(proportions), min=1.0e-6)
    cdf = torch.cumsum(proportions, dim=0)
    num_cols = int(generator.num_cols)

    cols: list[int] = []
    for col in range(num_cols):
        v = float(col) / float(num_cols) + 0.001
        sub_idx = int(torch.nonzero(cdf > v, as_tuple=False)[0, 0].item())
        if sub_names[sub_idx] in ("slope_up", "slope_down"):
            cols.append(col)
    env._slope_col_ids_cache = torch.tensor(cols, dtype=torch.long, device=env.device)
    return env._slope_col_ids_cache


def _get_slope_env_mask(env) -> torch.Tensor:
    """Return mask of envs currently assigned to slope terrains."""
    terrain = env.scene.terrain
    if terrain is None or not hasattr(terrain, "terrain_types"):
        return torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
    slope_cols = _get_slope_col_ids(env)
    if slope_cols.numel() == 0:
        return torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
    return torch.isin(terrain.terrain_types, slope_cols)


def slope_conditioned_foot_clearance_reward(
    env,
    std: float,
    tanh_mult: float,
    target_height: float,
    asset_cfg: SceneEntityCfg,
    slope_target_height: float = 0.22,
    slope_reward_gain: float = 1.30,
):
    """Increase foot-clearance incentive on slope terrains only."""
    base_reward = spot_mdp.foot_clearance_reward(
        env=env, std=std, tanh_mult=tanh_mult, target_height=target_height, asset_cfg=asset_cfg
    )
    slope_mask = _get_slope_env_mask(env)
    if not bool(torch.any(slope_mask).item()):
        return base_reward

    slope_reward = spot_mdp.foot_clearance_reward(
        env=env, std=std, tanh_mult=tanh_mult, target_height=slope_target_height, asset_cfg=asset_cfg
    )
    out = base_reward.clone()
    out[slope_mask] = torch.maximum(base_reward[slope_mask], slope_reward_gain * slope_reward[slope_mask])
    return out


@configclass
class WaypointVelocityCommandCfg(CommandTermCfg):
    """Waypoint-style velocity command generator config.

    Samples a target position in world frame and converts it to base-frame velocity command,
    similar to the factory navigation stack (target pose -> velocity/yaw command).
    """

    class_type: type = None
    asset_name: str = "robot"
    heading_control_stiffness: float = 1.8
    lin_gain: float = 1.0
    rotate_only_yaw_threshold: float = 0.70
    rel_standing_envs: float = 0.03

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = (-0.45, 3.00)
        lin_vel_y: tuple[float, float] = (-0.60, 0.60)
        ang_vel_z: tuple[float, float] = (-1.00, 1.00)
        target_offset_x: tuple[float, float] = (3.0, 9.0)
        target_offset_y: tuple[float, float] = (-3.0, 3.0)

    ranges: Ranges = Ranges()


class WaypointVelocityCommand(CommandTerm):
    """Generate base velocity command from sampled waypoint targets."""

    cfg: WaypointVelocityCommandCfg

    def __init__(self, cfg: WaypointVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self):
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        # sample target offsets in base-aligned local frame, then map to world.
        off_x = r.uniform_(*self.cfg.ranges.target_offset_x)
        off_y = r.uniform_(*self.cfg.ranges.target_offset_y)

        pos_w = self.robot.data.root_pos_w[env_ids, :2]
        yaw = self.robot.data.heading_w[env_ids]
        cy = torch.cos(yaw)
        sy = torch.sin(yaw)
        # local (x, y) -> world
        wx = cy * off_x - sy * off_y
        wy = sy * off_x + cy * off_y
        self.target_pos_w[env_ids, 0] = pos_w[:, 0] + wx
        self.target_pos_w[env_ids, 1] = pos_w[:, 1] + wy

        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    def _update_command(self):
        pos_w = self.robot.data.root_pos_w[:, :2]
        yaw = self.robot.data.heading_w
        dx = self.target_pos_w[:, 0] - pos_w[:, 0]
        dy = self.target_pos_w[:, 1] - pos_w[:, 1]
        dist = torch.sqrt(dx * dx + dy * dy)

        desired_heading = torch.atan2(dy, dx)
        yaw_err = torch.atan2(torch.sin(desired_heading - yaw), torch.cos(desired_heading - yaw))

        speed = torch.clamp(
            self.cfg.lin_gain * dist,
            min=0.0,
            max=float(max(abs(self.cfg.ranges.lin_vel_x[0]), abs(self.cfg.ranges.lin_vel_x[1]))),
        )
        vwx = speed * dx / (dist + 1.0e-6)
        vwy = speed * dy / (dist + 1.0e-6)

        cy = torch.cos(yaw)
        sy = torch.sin(yaw)
        vbx = cy * vwx + sy * vwy
        vby = -sy * vwx + cy * vwy
        wyaw = torch.clamp(
            self.cfg.heading_control_stiffness * yaw_err,
            min=self.cfg.ranges.ang_vel_z[0],
            max=self.cfg.ranges.ang_vel_z[1],
        )

        rotate_only = torch.abs(yaw_err) > float(max(0.05, self.cfg.rotate_only_yaw_threshold))
        vbx = torch.where(rotate_only, torch.zeros_like(vbx), vbx)
        vby = torch.where(rotate_only, torch.zeros_like(vby), vby)

        self.vel_command_b[:, 0] = torch.clamp(vbx, self.cfg.ranges.lin_vel_x[0], self.cfg.ranges.lin_vel_x[1])
        self.vel_command_b[:, 1] = torch.clamp(vby, self.cfg.ranges.lin_vel_y[0], self.cfg.ranges.lin_vel_y[1])
        self.vel_command_b[:, 2] = torch.clamp(wyaw, self.cfg.ranges.ang_vel_z[0], self.cfg.ranges.ang_vel_z[1])

        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[standing_env_ids, :] = 0.0

        # On slope terrains, keep lateral/yaw command envelope conservative.
        slope_mask = _get_slope_env_mask(self._env)
        if bool(torch.any(slope_mask).item()):
            self.vel_command_b[slope_mask, 1] = torch.clamp(self.vel_command_b[slope_mask, 1], -0.22, 0.22)
            self.vel_command_b[slope_mask, 2] = torch.clamp(self.vel_command_b[slope_mask, 2], -0.45, 0.45)


WaypointVelocityCommandCfg.class_type = WaypointVelocityCommand


class ExternalVelocityCommand(IsaacUniformVelocityCommand):
    """UniformVelocityCommand variant for externally injected commands.

    Keeps debug visualization (goal/current arrows) from the parent class,
    but disables internal command resampling/post-processing so external
    scripts can write `vel_command_b` directly each step.
    """

    def _resample_command(self, env_ids):
        return

    def _update_command(self):
        return


def terrain_success_by_type(env, env_ids) -> dict[str, float]:
    """Log per-terrain success rates from reset outcomes.

    Success is defined as episode timeout (`reset_time_outs=True`) on reset envs.
    This gives a practical "survived full episode" success metric per terrain type.
    """

    terrain = env.scene.terrain
    if terrain is None or not hasattr(terrain, "terrain_types"):
        return {}

    if isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        if ids.numel() == 0:
            return {}

    terrain_types = terrain.terrain_types[ids]
    # Success = true episode time limit reached (exclude out-of-bounds timeout-like term).
    try:
        time_outs = env.termination_manager.get_term("time_out")[ids]
    except Exception:
        # Fallback for API changes.
        time_outs = env.reset_time_outs[ids]

    generator = terrain.cfg.terrain_generator
    if generator is None or not hasattr(generator, "sub_terrains"):
        return {}

    sub_names = list(generator.sub_terrains.keys())
    # Reporting labels for mixed rough terrain setup.
    label_map = {
        "flat": "flat",
        "stairs_up": "stairs_up",
        "stairs_from_pit": "stairs_down",
        "slope_up": "slope_up",
        "slope_down": "slope_down",
    }
    report_names = [label_map.get(name, name) for name in sub_names]

    proportions = torch.tensor([generator.sub_terrains[k].proportion for k in sub_names], dtype=torch.float32, device=env.device)
    proportions = proportions / torch.clamp(torch.sum(proportions), min=1.0e-6)

    # Reconstruct curriculum column->sub-terrain assignment (same logic as TerrainGenerator).
    col_to_sub_idx: list[int] = []
    cdf = torch.cumsum(proportions, dim=0)
    num_cols = int(generator.num_cols)
    for col in range(num_cols):
        v = float(col) / float(num_cols) + 0.001
        sub_idx = int(torch.nonzero(cdf > v, as_tuple=False)[0, 0].item())
        col_to_sub_idx.append(sub_idx)

    # Persistent cumulative counters on env.
    if not hasattr(env, "_terrain_success_stats"):
        env._terrain_success_stats = {
            "episodes": torch.zeros(len(sub_names), dtype=torch.long, device=env.device),
            "successes": torch.zeros(len(sub_names), dtype=torch.long, device=env.device),
        }
    stats = env._terrain_success_stats

    out: dict[str, float] = {}
    for sub_idx, sub_name in enumerate(sub_names):
        report_name = report_names[sub_idx]
        cols = [c for c, idx in enumerate(col_to_sub_idx) if idx == sub_idx]
        if len(cols) == 0:
            # Keep keys visible even if mapping is empty (should not happen in normal setup).
            out[f"{report_name}_success_rate_step"] = 0.0
            out[f"{report_name}_success_rate_cum"] = 0.0
            continue
        col_ids = torch.tensor(cols, dtype=torch.long, device=env.device)
        mask = torch.isin(terrain_types, col_ids)
        ep_count = int(mask.sum().item())
        if ep_count == 0:
            # No reset samples for this terrain in this call: keep step=0, report cumulative stats.
            total_eps = int(stats["episodes"][sub_idx].item())
            total_succ = int(stats["successes"][sub_idx].item())
            cum_rate = float(total_succ) / float(max(1, total_eps))
            out[f"{report_name}_success_rate_step"] = 0.0
            out[f"{report_name}_success_rate_cum"] = cum_rate
            continue

        succ_count = int((time_outs & mask).sum().item())
        stats["episodes"][sub_idx] += ep_count
        stats["successes"][sub_idx] += succ_count

        step_rate = float(succ_count) / float(ep_count)
        total_eps = int(stats["episodes"][sub_idx].item())
        total_succ = int(stats["successes"][sub_idx].item())
        cum_rate = float(total_succ) / float(max(1, total_eps))

        out[f"{report_name}_success_rate_step"] = step_rate
        out[f"{report_name}_success_rate_cum"] = cum_rate

    return out


ROUGH_MIX_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(12.0, 12.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        # Up-stairs (normal climb)
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.22,
            step_height_range=(0.10, 0.25),
            step_width=1.00,
            platform_width=2.0,
            border_width=0.25,
            holes=False,
        ),
        # Pit-to-upstairs style (inverted pyramid stairs)
        "stairs_from_pit": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.18,
            step_height_range=(0.10, 0.25),
            step_width=1.00,
            platform_width=2.0,
            border_width=0.25,
            holes=False,
        ),
        # Gentle uphill slope (angle close to current factory ramp profile).
        # "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
        #     proportion=0.20,
        #     slope_range=(0.10, 0.40),
        #     platform_width=0.0,
        #     border_width=0.25,
        #     function=random_directional_slope_terrain,
        # ),
        # Downhill slope with random steepness independent of terrain difficulty.
        # "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        #     proportion=0.20,
        #     slope_range=(0.10, 0.40),
        #     platform_width=0.0,
        #     border_width=0.25,
        #     function=random_directional_slope_terrain,
        # ),
    },
)


SPOT_HORSE_CFG = SPOT_CFG.replace(
    actuators={
        "spot_hip": DelayedPDActuatorCfg(
            joint_names_expr=[".*_h[xy]"],
            effort_limit=125.0,
            stiffness=126.0,
            damping=3.0,
            min_delay=0,
            max_delay=0,
        ),
        "spot_knee": RemotizedPDActuatorCfg(
            joint_names_expr=[".*_kn"],
            joint_parameter_lookup=joint_parameter_lookup,
            effort_limit=155.0,
            stiffness=136.0,
            damping=3.2,
            min_delay=0,
            max_delay=0,
        ),
    }
)


@configclass
class SpotRoughDepthActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.28, use_default_offset=True)


@configclass
class SpotRoughDepthCommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = WaypointVelocityCommandCfg(
        class_type=WaypointVelocityCommand,
        asset_name="robot",
        resampling_time_range=(8.0, 12.0),
        rel_standing_envs=0.03,
        debug_vis=True,
        ranges=WaypointVelocityCommandCfg.Ranges(
            # Sim-only stair-speed profile:
            # bias command distribution to forward tracking, reduce aggressive
            # lateral/yaw commands that often trigger edge catches on risers.
            # Include reverse command for recovery behavior when a foot gets stuck.
            lin_vel_x=(-0.35, 2.20),
            lin_vel_y=(-0.35, 0.35),
            ang_vel_z=(-0.70, 0.70),
            target_offset_x=(3.0, 9.0),
            target_offset_y=(-3.0, 3.0),
        ),
    )


@configclass
class SpotRoughDepthObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 1.0),
        )
        def __post_init__(self):
            # NOTE:
            # `enable_corruption=False` disables term-level observation noise at runtime.
            # Noise values are kept for optional future re-enable.
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SpotRoughDepthEventCfg:
    """Configuration for randomization."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.4),
            "dynamic_friction_range": (0.6, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (-1.0, 1.0),
            "operation": "add",
        },
    )

    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-2.0, 2.0),
                "y": (-1.5, 1.5),
                "z": (-0.5, 0.5),
                "roll": (-0.9, 0.9),
                "pitch": (-0.9, 0.9),
                "yaw": (-1.4, 1.4),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=spot_mdp.reset_joints_around_default,
        mode="reset",
        params={
            "position_range": (-0.25, 0.25),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(12.0, 20.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.8, 0.8), "y": (-0.8, 0.8)},
        },
    )


@configclass
class SpotRoughDepthRewardsCfg:
    # -- task
    air_time = RewardTermCfg(
        func=spot_mdp.air_time_reward,
        weight=0.8,
        params={
            "mode_time": 0.3,
            "velocity_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    base_angular_velocity = RewardTermCfg(
        func=spot_mdp.base_angular_velocity_reward,
        weight=5.0,
        params={"std": 2.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    base_linear_velocity = RewardTermCfg(
        func=spot_mdp.base_linear_velocity_reward,
        weight=20.0,
        params={"std": 1.0, "ramp_rate": 0.5, "ramp_at_vel": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    foot_clearance = RewardTermCfg(
        weight=5.2,
        func=slope_conditioned_foot_clearance_reward,
        params={
            "std": 0.035,
            "tanh_mult": 2.4,
            "target_height": 0.19,
            "slope_target_height": 0.23,
            "slope_reward_gain": 1.35,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    gait = RewardTermCfg(
        func=spot_mdp.GaitReward,
        weight=5.0,
        params={
            "std": 0.10,
            "max_err": 0.20,
            "velocity_threshold": 0.5,
            "synced_feet_pair_names": (("fl_foot", "hr_foot"), ("fr_foot", "hl_foot")),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )

    # -- penalties
    action_smoothness = RewardTermCfg(func=spot_mdp.action_smoothness_penalty, weight=-0.70)
    air_time_variance = RewardTermCfg(
        func=spot_mdp.air_time_variance_penalty,
        weight=-1.2,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    base_motion = RewardTermCfg(func=spot_mdp.base_motion_penalty, weight=-1.5, params={"asset_cfg": SceneEntityCfg("robot")})
    base_orientation = RewardTermCfg(
        func=spot_mdp.base_orientation_penalty, weight=-2.2, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    foot_slip = RewardTermCfg(
        func=spot_mdp.foot_slip_penalty,
        weight=-0.35,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 1.0,
        },
    )
    joint_acc = RewardTermCfg(
        func=spot_mdp.joint_acceleration_penalty,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )
    joint_pos = RewardTermCfg(
        func=spot_mdp.joint_position_penalty,
        weight=-0.4,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )
    joint_torques = RewardTermCfg(
        func=spot_mdp.joint_torques_penalty,
        weight=-5.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_vel = RewardTermCfg(
        func=spot_mdp.joint_velocity_penalty,
        weight=-1.0e-2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )


@configclass
class SpotRoughDepthTerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    body_contact = DoneTerm(
        func=mdp.illegal_contact,
        # Sim-only stair-speed training:
        # do not terminate on leg contacts; keep torso-ground crashes as fail.
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body"]), "threshold": 1.2},
    )
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 4.0},
        time_out=True,
    )


@configclass
class SpotRoughDepthCurriculumCfg:
    """Curriculum + diagnostics terms for rough-depth training."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    terrain_success_by_type = CurrTerm(func=terrain_success_by_type)


@configclass
class SpotRoughDepthEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for Spot in rough terrain with height sensing."""

    observations: SpotRoughDepthObservationsCfg = SpotRoughDepthObservationsCfg()
    actions: SpotRoughDepthActionsCfg = SpotRoughDepthActionsCfg()
    commands: SpotRoughDepthCommandsCfg = SpotRoughDepthCommandsCfg()

    rewards: SpotRoughDepthRewardsCfg = SpotRoughDepthRewardsCfg()
    terminations: SpotRoughDepthTerminationsCfg = SpotRoughDepthTerminationsCfg()
    events: SpotRoughDepthEventCfg = SpotRoughDepthEventCfg()
    curriculum: SpotRoughDepthCurriculumCfg = SpotRoughDepthCurriculumCfg()

    viewer = ViewerCfg(eye=(10.5, 10.5, 0.3), origin_type="world", env_index=0, asset_name="robot")
    # Train default: keep depth camera disabled to reduce VRAM and improve throughput.
    enable_front_depth_camera: bool = False

    def __post_init__(self):
        super().__post_init__()

        self.decimation = 8
        self.episode_length_s = 20.0
        self.sim.dt = 0.0015
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"

        self.scene.contact_forces.update_period = self.sim.dt

        # Disable requested randomizations for more deterministic training/play.
        self.events.add_base_mass = None
        self.events.push_robot = None

        self.scene.robot = SPOT_HORSE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=ROUGH_MIX_TERRAIN_CFG,
            max_init_terrain_level=4,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )

        # Enable terrain height scanner for foothold-aware locomotion.
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/body",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )

        # Optional front depth camera for external obstacle-avoid modules.
        # It is intentionally not included in policy observations.
        if self.enable_front_depth_camera:
            self.scene.front_depth_camera = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/body/front_depth_camera",
                offset=TiledCameraCfg.OffsetCfg(pos=(0.35, 0.0, 0.12), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
                data_types=["distance_to_camera"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0,
                    focus_distance=400.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.15, 10.0),
                ),
                width=64,
                height=48,
            )
        else:
            self.scene.front_depth_camera = None

@configclass
class SpotRoughDepthEnvCfg_PLAY(SpotRoughDepthEnvCfg):
    def __post_init__(self) -> None:
        # Play/factory driving default: enable depth camera for obstacle avoidance modules.
        self.enable_front_depth_camera = True
        super().__post_init__()

        # In factory play, high-level nav script writes velocity commands directly each step.
        # Use external command term so internal command updates never overwrite injected cmd.
        self.commands.base_velocity = mdp.UniformVelocityCommandCfg(
            class_type=IsaacUniformVelocityCommand,
            asset_name="robot",
            resampling_time_range=(1.0e9, 1.0e9),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=True,
            ranges=mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.45, 3.00),
                lin_vel_y=(-0.60, 0.60),
                ang_vel_z=(-1.00, 1.00),
            ),
        )

        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        self.scene.terrain.max_init_terrain_level = None

        if self.scene.terrain.terrain_generator is not None:
            # Keep play grid smaller for closer robot visibility.
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 8
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
