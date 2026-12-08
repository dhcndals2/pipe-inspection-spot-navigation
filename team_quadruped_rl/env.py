# env.py — GAE 4족 로봇 험지 보행 RL 환경
# 프레임워크: Isaac Lab (ManagerBasedRLEnv)
# 하드웨어: STS3215 12V 서보, BNO IMU
# 목표: 험지(Rough Terrain) 보행

from __future__ import annotations
import math
import torch

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
import isaaclab.terrains as terrain_gen
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.utils.noise import GaussianNoiseCfg
from isaaclab.envs import mdp

# 지형 관련 MDP 함수들을 동적으로 임포트 (버전에 따라 위치가 다를 수 있음)
try:
    from isaaclab.envs.mdp.curriculum import terrain_levels
except (ImportError, ModuleNotFoundError):
    try:
        from isaaclab.envs.mdp import terrain_levels
    except (ImportError, AttributeError):
        terrain_levels = None # 폴백

try:
    from isaaclab.envs.mdp.events import reset_root_state_with_terrain
except (ImportError, ModuleNotFoundError):
    try:
        from isaaclab.envs.mdp import reset_root_state_with_terrain
    except (ImportError, AttributeError):
        reset_root_state_with_terrain = mdp.reset_root_state_uniform # 폴백

from isaaclab.managers import (
    ActionTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
    EventTermCfg,
    CurriculumTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from robot_cfg import ROBOT_CFG

FOOT_BODY_NAMES = ["leg_foot", "leg_foot_2", "leg_foot_3", "leg_foot_4"]
NON_FOOT_LEG_BODY_NAMES = [
    "leg_right_thigh", "leg_left_thigh", "leg_right_thigh_2", "leg_left_thigh_2",
    "leg_calf", "leg_calf_2", "leg_calf_3", "leg_calf_4",
]


# ─────────────────────────────────────────────────────────────────────────────
# [1] 커스텀 보상 함수
# ─────────────────────────────────────────────────────────────────────────────

def custom_base_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """몸체 높이를 지수 함수(Exponential) 형태로 보상 — 험지에서 배가 끌리지 않게."""
    asset = env.scene[asset_cfg.name]    # 현재 위치의 지형 높이 (버전에 따라 메소드명이 다를 수 있음)
    current_height = asset.data.root_pos_w[:, 2]
    terrain = env.scene.terrain
    xy = asset.data.root_pos_w[:, :2]
    if hasattr(terrain, "get_heights"):
        terrain_height = terrain.get_heights(xy)
    elif hasattr(terrain, "compute_heights"):
        terrain_height = terrain.compute_heights(xy)
    else:
        # 지형이 없는 경우(평지) 0.0 처리
        terrain_height = torch.zeros_like(current_height)
        
    # 상대 높이
    relative_height = current_height - terrain_height
    return torch.exp(-torch.square(relative_height - target_height) / (std**2))

def custom_base_height_below_minimum(
    env: ManagerBasedRLEnv, minimum_height: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """몸체 높이가 지면 기준(Relative)으로 임계치보다 낮으면 True 반환 (종료 조건)"""
    asset: Articulation = env.scene[asset_cfg.name]
    current_height = asset.data.root_pos_w[:, 2]
    
    # 지형 높이 가져오기
    terrain = env.scene.terrain
    xy = asset.data.root_pos_w[:, :2]
    if hasattr(terrain, "get_heights"):
        terrain_height = terrain.get_heights(xy)
    elif hasattr(terrain, "compute_heights"):
        terrain_height = terrain.compute_heights(xy)
    else:
        terrain_height = torch.zeros_like(current_height)

    return (current_height - terrain_height) < minimum_height


def track_lin_vel_xy_rel_exp(
    env: ManagerBasedRLEnv,
    std_ratio: float,
    command_name: str,
    min_command_norm: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """선속도 추종 보상 (상대 오차 기반).

    보상은 절대 오차(m/s)가 아니라, 명령 속도 크기 대비 오차 비율로 계산한다.
    예) 명령 0.30 m/s에서 오차 0.09 m/s -> 상대 오차 30%
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]

    err_norm = torch.linalg.norm(cmd_xy - vel_xy, dim=1)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    denom = torch.clamp(cmd_norm, min=min_command_norm)
    rel_err = err_norm / denom

    return torch.exp(-torch.square(rel_err) / (std_ratio**2))


def custom_feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    min_command_norm: float = 0.10,
    max_rel_err_for_reward: float = 0.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """발을 들고 걷는 동작(air-time)을 장려하되, 선속도 추종이 될 때만 보상.

    max_rel_err_for_reward=0.40은 대략 '속도 추종 60% 미만' 구간에서
    발 들기 보상을 차단하는 기준으로 사용한다.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]

    # 기본 air-time 보상은 음수로 내려가지 않게 clamp하여 불필요한 노이즈를 줄임.
    reward = torch.sum(torch.clamp(last_air_time - threshold, min=0.0) * first_contact, dim=1)

    # 선속도 명령이 충분히 있고, 실제로 추종 중일 때만 보상 지급.
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    err_norm = torch.linalg.norm(cmd_xy - vel_xy, dim=1)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    rel_err = err_norm / torch.clamp(cmd_norm, min=min_command_norm)

    gait_gate = (cmd_norm > min_command_norm) & (rel_err <= max_rel_err_for_reward)
    reward *= gait_gate.float()
    return reward


def custom_unnecessary_feet_air_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    min_command_norm: float = 0.08,
    max_rel_err_for_air: float = 0.40,
    grace_air_time: float = 0.10,
    max_penalty_per_foot: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """선속도 추종이 안 되거나 저속 정지일 때 발을 드는 행동을 패널티."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    is_contact = torch.max(torch.norm(contact_forces, dim=-1), dim=1)[0] > threshold

    # 현재 공중에 떠 있는 발들의 air-time 합.
    # 짧은 스윙은 허용(grace)하고, 패널티가 과도하게 커지지 않게 상한을 둔다.
    current_air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    excessive_air_time = torch.clamp(current_air_time - grace_air_time, min=0.0, max=max_penalty_per_foot)
    air_time_sum = torch.sum(excessive_air_time * (~is_contact).float(), dim=1)

    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    err_norm = torch.linalg.norm(cmd_xy - vel_xy, dim=1)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    rel_err = err_norm / torch.clamp(cmd_norm, min=min_command_norm)

    bad_context = (cmd_norm <= min_command_norm) | (rel_err > max_rel_err_for_air)
    return air_time_sum * bad_context.float()


def custom_feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """발 접지 중 XY 미끄럼 속도 패널티.

    NVIDIA IsaacLab/ETH legged_gym에서 흔히 쓰는 feet_slide 패널티와 같은 의도:
    접지한 발이 지면 위에서 끌리지 않도록 유도한다.
    """
    # contact state from contact-force history
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    is_contact = torch.max(torch.norm(contact_forces, dim=-1), dim=1)[0] > threshold

    # foot xy velocity
    asset: Articulation = env.scene[asset_cfg.name]
    foot_vel_xy = torch.norm(asset.data.body_lin_vel_w[:, sensor_cfg.body_ids, :2], dim=-1)

    # penalize only when in contact
    return torch.sum(foot_vel_xy * is_contact.float(), dim=1)


def custom_foot_contact_binary(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """발 접촉 상태(0/1) 관측."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    is_contact = torch.max(torch.norm(contact_forces, dim=-1), dim=1)[0] > threshold
    return is_contact.float()


def custom_tilt_angle(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """몸체 기울기 각도(라디안) 관측."""
    asset: Articulation = env.scene[asset_cfg.name]
    tilt = torch.acos(torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0))
    return tilt.unsqueeze(1)


def custom_base_height_relative(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """지형 대비 몸체 상대 높이 관측."""
    asset: Articulation = env.scene[asset_cfg.name]
    current_height = asset.data.root_pos_w[:, 2]
    terrain = env.scene.terrain
    xy = asset.data.root_pos_w[:, :2]
    if hasattr(terrain, "get_heights"):
        terrain_height = terrain.get_heights(xy)
    elif hasattr(terrain, "compute_heights"):
        terrain_height = terrain.compute_heights(xy)
    else:
        terrain_height = torch.zeros_like(current_height)
    return (current_height - terrain_height).unsqueeze(1)


def custom_trot_diagonal_on_forward(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    min_forward_cmd: float = 0.10,
    max_lateral_cmd: float = 0.08,
    max_yaw_cmd: float = 0.25,
    min_actual_forward_vel: float = 0.05,
    max_rel_err_for_reward: float = 0.35,
    max_tilt_for_reward: float = 0.28,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """직진 명령 구간에서만 대각선 트롯 패턴(FR+RL / FL+RR)을 보상.

    단, 실제 전진이 나오고(vel_x), 선속도 상대 오차가 낮고(rel_err),
    몸체 기울기(roll/pitch)가 작은 경우에만 보상을 준다.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    contacts = (torch.max(torch.norm(contact_forces, dim=-1), dim=1)[0] > threshold).float()

    # FOOT_BODY_NAMES 순서 가정:
    # 0: FR(leg_foot), 1: FL(leg_foot_2), 2: RR(leg_foot_3), 3: RL(leg_foot_4)
    c_fr, c_fl, c_rr, c_rl = contacts[:, 0], contacts[:, 1], contacts[:, 2], contacts[:, 3]

    # 대각선 페어 내부 일치(FR~RL, FL~RR)
    diag1_same = 1.0 - torch.abs(c_fr - c_rl)
    diag2_same = 1.0 - torch.abs(c_fl - c_rr)
    # 두 대각선 그룹 간 반위상(하나는 접지, 다른 하나는 스윙)
    group_opposite = torch.abs(c_fr - c_fl)

    # 트롯 특성(대체로 2발 지지) 유도: 접지 발 수가 2에 가까울수록 보상
    num_contacts = contacts.sum(dim=1)
    two_foot_factor = torch.exp(-torch.square(num_contacts - 2.0) / (0.75**2))

    trot_score = diag1_same * diag2_same * group_opposite * two_foot_factor

    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    vel_x = vel_xy[:, 0]

    err_norm = torch.linalg.norm(cmd_xy - vel_xy, dim=1)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    rel_err = err_norm / torch.clamp(cmd_norm, min=0.05)

    # mdp.bad_orientation과 같은 기준: acos(-projected_gravity_z)
    tilt_angle = torch.acos(torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0))

    forward_gate = (
        (cmd[:, 0] > min_forward_cmd)
        & (torch.abs(cmd[:, 1]) <= max_lateral_cmd)
        & (torch.abs(cmd[:, 2]) <= max_yaw_cmd)
    )
    stable_gate = (
        (vel_x >= min_actual_forward_vel)
        & (rel_err <= max_rel_err_for_reward)
        & (tilt_angle <= max_tilt_for_reward)
    )
    return trot_score * (forward_gate & stable_gate).float()


def custom_unstable_diagonal_support_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    min_forward_cmd: float = 0.10,
    max_lateral_cmd: float = 0.08,
    max_yaw_cmd: float = 0.25,
    max_rel_err_for_stable: float = 0.35,
    min_tilt_for_penalty: float = 0.22,
    min_forward_vel_for_stable: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """직진 구간에서 불안정한 대각선 2발 지지를 패널티.

    FR+RL 또는 FL+RR만 지지한 상태가
    - 속도 추종이 나쁘거나
    - 실제 전진이 거의 없거나
    - 기울기가 큰 경우
    에 패널티를 부여해 '기울어진 정지/버티기' 패턴을 억제한다.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    contact = torch.max(torch.norm(contact_forces, dim=-1), dim=1)[0] > threshold

    c_fr, c_fl, c_rr, c_rl = contact[:, 0], contact[:, 1], contact[:, 2], contact[:, 3]
    diag1_only = c_fr & c_rl & (~c_fl) & (~c_rr)
    diag2_only = c_fl & c_rr & (~c_fr) & (~c_rl)
    diagonal_two_support = diag1_only | diag2_only

    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    vel_x = vel_xy[:, 0]

    err_norm = torch.linalg.norm(cmd_xy - vel_xy, dim=1)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    rel_err = err_norm / torch.clamp(cmd_norm, min=0.05)
    tilt_angle = torch.acos(torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0))

    forward_context = (
        (cmd[:, 0] > min_forward_cmd)
        & (torch.abs(cmd[:, 1]) <= max_lateral_cmd)
        & (torch.abs(cmd[:, 2]) <= max_yaw_cmd)
    )

    unstable = (
        (rel_err > max_rel_err_for_stable)
        | (tilt_angle > min_tilt_for_penalty)
        | (vel_x < min_forward_vel_for_stable)
    )

    tilt_scale = torch.clamp((tilt_angle - min_tilt_for_penalty) / 0.25, min=0.0, max=1.0)
    err_scale = torch.clamp((rel_err - max_rel_err_for_stable) / 0.50, min=0.0, max=1.0)
    low_vel_scale = torch.clamp((min_forward_vel_for_stable - vel_x) / min_forward_vel_for_stable, min=0.0, max=1.0)
    severity = torch.clamp(0.50 * tilt_scale + 0.35 * err_scale + 0.15 * low_vel_scale, min=0.0, max=1.0)

    return diagonal_two_support.float() * forward_context.float() * unstable.float() * severity


# ─────────────────────────────────────────────────────────────────────────────
# [2] 지형 설정 (Flat Terrain)
# ─────────────────────────────────────────────────────────────────────────────

ROUGH_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=terrain_gen.TerrainGeneratorCfg(
        seed=0,
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        # Flat-only 학습: 지형 다양화 비활성화
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
        },
    ),
    max_init_terrain_level=0,
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.8,
        dynamic_friction=1.6,
    ),
    debug_vis=False,
)

# ─────────────────────────────────────────────────────────────────────────────
# [3] 행동 (Action)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class ActionsCfg:
    """12-DOF 관절 위치 제어 (STS3215 피드백 기반)"""
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.35, # 0.5 -> 0.35 (과도한 발 스윙/미끄럼 억제)
        use_default_offset=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# [4] 관측 (Observation)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class ObservationsCfg:
    """험지 보행을 위한 관측 공간 (Height Scan 포함)"""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # BNO IMU 고정밀 관성 데이터
        base_vel = ObservationTermCfg(func=mdp.base_lin_vel, scale=2.0, noise=GaussianNoiseCfg(std=0.0))
        base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25, noise=GaussianNoiseCfg(std=0.0))
        projected_gravity = ObservationTermCfg(func=mdp.projected_gravity,  scale=1.0)

        # 속도 명령
        velocity_commands = ObservationTermCfg(
            func=mdp.generated_commands, scale=1.0,
            params={"command_name": "base_velocity"},
        )

        # STS3215 피드백: 관절 위치 & 속도
        joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel, scale=1.0)
        joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObservationTermCfg(func=mdp.last_action, scale=1.0)

        # 보행 안정성에 직접적으로 유효한 상태량
        foot_contact = ObservationTermCfg(
            func=custom_foot_contact_binary,
            scale=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
                "threshold": 1.0,
            },
        )
        base_height_rel = ObservationTermCfg(
            func=custom_base_height_relative,
            scale=5.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        tilt_angle = ObservationTermCfg(
            func=custom_tilt_angle,
            scale=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        height_scan = ObservationTermCfg(
            func=mdp.height_scan,
            scale=1.0,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.0},
            clip=(-1.0, 1.0),
        )

        # 발 접촉 센서 (실제 하드웨어에 없으므로 관측에서 제외)
        # foot_contact = ObservationTermCfg(
        #     func=mdp.contact_forces,
        #     scale=0.01,
        #     params={
        #         "sensor_cfg": SceneEntityCfg(
        #             "contact_forces",
        #             body_names=[
        #                 "leg_foot", "leg_foot_2", "leg_foot_3", "leg_foot_4"
        #             ],
        #         ),
        #         "threshold": 1.0,
        #     },
        # )

        # Height Scan (실제 하드웨어에 없으므로 관측에서 제외 - Blind Locomotion)
        # height_scan = ObservationTermCfg(
        #     func=mdp.height_scan,
        #     scale=1.0,
        #     noise=GaussianNoiseCfg(std=0.01),  # BNO 수준 노이즈
        #     params={
        #         "sensor_cfg": SceneEntityCfg("height_scanner"),
        #         "offset": 0.0,
        #     },
        #     clip=(-1.0, 1.0),
        # )

        def __post_init__(self):
            # 시뮬레이션 최고 성능 우선: 관측 노이즈 비활성화
            self.enable_corruption = False
            self.concatenate_terms = True # 데이터 직렬화 다시 활성화 (모두 벡터 형태이므로)

    @configclass
    class CriticCfg(ObservationGroupCfg):
        # Critic은 privileged 정보를 최대 활용
        base_vel = ObservationTermCfg(func=mdp.base_lin_vel, scale=2.0)
        base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, scale=1.0)
        velocity_commands = ObservationTermCfg(
            func=mdp.generated_commands, scale=1.0,
            params={"command_name": "base_velocity"},
        )
        joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel, scale=1.0)
        joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObservationTermCfg(func=mdp.last_action, scale=1.0)
        foot_contact = ObservationTermCfg(
            func=custom_foot_contact_binary,
            scale=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
                "threshold": 1.0,
            },
        )
        base_height_rel = ObservationTermCfg(
            func=custom_base_height_relative,
            scale=5.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        tilt_angle = ObservationTermCfg(
            func=custom_tilt_angle,
            scale=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        height_scan = ObservationTermCfg(
            func=mdp.height_scan,
            scale=1.0,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.0},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ─────────────────────────────────────────────────────────────────────────────
# [5] 보상 (Reward)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class RewardsCfg:
    """험지 보행 특화 보상 설계"""

    # ── 양성 보상 (Essential) ────────────────────────────────────────────────
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.20)

    # 속도 추종 (핵심 목표)
    track_lin_vel_xy_exp = RewardTermCfg(
        # 로그 키 호환을 위해 이름은 유지하고, 계산식만 상대 오차 기반으로 변경.
        func=track_lin_vel_xy_rel_exp,
        weight=5.0,
        params={
            "std_ratio": 0.30,          # 허들 완화: 상대 오차 30%에서 exp(-1)
            "command_name": "base_velocity",
            "min_command_norm": 0.05,   # 저속/정지 명령에서 분모 폭주 방지
        },
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp, weight=1.0,
        params={"std": 0.20, "command_name": "base_velocity"},
    )


    # Trot Gait 장려: 발이 공중에 떠 있는 시간 보상
    feet_air_time = RewardTermCfg(
        func=custom_feet_air_time,
        weight=0.03,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=FOOT_BODY_NAMES,
            ),
            "command_name": "base_velocity",
            "threshold": 0.12,
            "min_command_norm": 0.08,
            "max_rel_err_for_reward": 0.40,  # 추종 60% 미만이면 air-time 보상 차단
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    unnecessary_feet_air = RewardTermCfg(
        func=custom_unnecessary_feet_air_penalty,
        weight=-0.06,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "command_name": "base_velocity",
            "threshold": 1.0,
            "min_command_norm": 0.08,
            "max_rel_err_for_air": 0.40,  # 추종 60% 미만 구간의 발 들기 패널티
            "grace_air_time": 0.10,
            "max_penalty_per_foot": 0.08,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # 직진 명령 구간에서만 대각선 트롯 위상 보상
    trot_diagonal_forward = RewardTermCfg(
        func=custom_trot_diagonal_on_forward,
        weight=0.08,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "command_name": "base_velocity",
            "threshold": 1.0,
            "min_forward_cmd": 0.10,
            "max_lateral_cmd": 0.08,
            "max_yaw_cmd": 0.25,
            "min_actual_forward_vel": 0.06,
            "max_rel_err_for_reward": 0.30,
            "max_tilt_for_reward": 0.24,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # 대각선 2발 지지 자체를 금지하지는 않되, 불안정한 버티기 패턴은 명확히 억제.
    unstable_diagonal_support = RewardTermCfg(
        func=custom_unstable_diagonal_support_penalty,
        weight=-0.35,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "command_name": "base_velocity",
            "threshold": 1.0,
            "min_forward_cmd": 0.10,
            "max_lateral_cmd": 0.08,
            "max_yaw_cmd": 0.25,
            "max_rel_err_for_stable": 0.35,
            "min_tilt_for_penalty": 0.22,
            "min_forward_vel_for_stable": 0.05,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # ── 패널티 (Minimum Constraints) ──────────────────────────────────────────
    # 몸체가 뒤집히거나 닿는 것 방지 (가장 중요)
    undesired_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link"],
            ),
            "threshold": 1.0,
        },
    )
    # ETH/legged_gym 계열처럼 발 이외 링크(허벅지/종아리) 지면 접촉을 억제.
    undesired_contacts_legs = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-0.6,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=NON_FOOT_LEG_BODY_NAMES,
            ),
            "threshold": 1.0,
        },
    )
    # Reference tuning direction:
    # - IsaacLab velocity tasks: lin_vel_z / ang_vel_xy / torques / action_rate penalties
    # - legged_gym: orientation & feet_slide style regularization
    lin_vel_z_l2         = RewardTermCfg(func=mdp.lin_vel_z_l2,         weight=-2.0)
    ang_vel_xy_l2        = RewardTermCfg(func=mdp.ang_vel_xy_l2,        weight=-0.30)
    flat_orientation_l2  = RewardTermCfg(func=mdp.flat_orientation_l2,  weight=-4.6)
    joint_torques_l2     = RewardTermCfg(func=mdp.joint_torques_l2,     weight=-2.0e-5)
    base_height_exp      = RewardTermCfg(
        func=custom_base_height_exp,
        weight=0.50,
        params={"target_height": 0.20, "std": 0.035, "asset_cfg": SceneEntityCfg("robot")},
    )
    feet_slide = RewardTermCfg(
        func=custom_feet_slide,
        weight=-0.45,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "asset_cfg": SceneEntityCfg("robot"),
            "threshold": 1.0,
        },
    )

    # 부드러운 움직임 및 안전
    termination_penalty = RewardTermCfg(func=mdp.is_terminated, weight=-4.0)
    action_rate_l2       = RewardTermCfg(func=mdp.action_rate_l2,       weight=-0.04)
    joint_pos_limits     = RewardTermCfg(func=mdp.joint_pos_limits,     weight=-1.0) # -5.0 -> -1.0 (규제 완화)


# ─────────────────────────────────────────────────────────────────────────────
# [6] 종료 조건 (Termination)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)

    # 자세가 너무 많이 기울면 종료 (험지라서 허용 범위 넓힘)
    bad_orientation = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.72},   # 약 41도: 기존보다 완화하되 과도한 기울기 방지
    )

    # 몸 높이가 너무 낮으면 종료 (지형 높이 기준 - 파인 땅에서도 안전)
    # 지형 높이 API가 없는 경우 음수 지형에서 즉시 리셋되는 문제 때문에 비활성화
    # base_height_termination = TerminationTermCfg(
    #     func=custom_base_height_below_minimum,
    #     params={"minimum_height": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    # )

    # 몸통(base_link)이 지면에 닿으면 종료 (높이 센서 대신 물리적 충돌로 판단)
    illegal_contact = TerminationTermCfg(
        func=getattr(mdp, "illegal_contact", mdp.time_out), # mdp.illegal_contact가 있으면 사용, 없으면 우회
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]), "threshold": 1.0},
    ) if hasattr(mdp, "illegal_contact") else None



# ─────────────────────────────────────────────────────────────────────────────
# [7] 속도 명령 (Commands)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            # 로봇 크기 기준으로 속도 범위를 축소.
            # 후진(-x)은 전진(+x)보다 난이도가 높아 비대칭으로 더 낮게 설정.
            lin_vel_x=(-0.15, 0.30),
            lin_vel_y=(-0.10, 0.10),
            # 1단계 추종 정밀도 강화: yaw 난이도 축소 후, 안정화되면 점진 확대 권장
            ang_vel_z=(-0.30, 0.30),
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# [8] 이벤트 (Domain Randomization) — 험지용으로 강화
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class EventsCfg:
    """무작위화 및 이벤트 (훈련 초기화를 위해 현재는 주석 처리됨 - 삭제하지 말 것)"""

    # # 시작 시 지면 마찰력 랜덤화 (0.5~1.5)
    # physics_material = EventTermCfg(
    #     func=mdp.randomize_rigid_body_material,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
    #         "static_friction_range": (0.7, 1.3),
    #         "dynamic_friction_range": (0.5, 1.0),
    #         "restitution_range": (0.0, 0.0),
    #         "num_buckets": 64,
    #     },
    # )

    # # 몸체 질량 랜덤화 (+/- 0.5kg)
    # randomize_mass = EventTermCfg(
    #     func=mdp.randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="base"),
    #         "mass_distribution_params": (-0.5, 0.5),
    #         "operation": "add",
    #     },
    # )

    # 리셋: 험지 위 고정 위치 (지면 높이에 맞춰 소환)
    reset_base = EventTermCfg(
        func=reset_root_state_with_terrain,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # 관절 상태 초기화 (고정된 기본 자세)
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0), # 1.0배 (기본값 고정)
            "velocity_range": (0.0, 0.0),
        },
    )

    # # 외란 (랜덤 힘 가하기 — 험지 충격 시뮬레이션)
    # push_robot = EventTermCfg(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(10.0, 15.0),
    #     params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    # )


# ─────────────────────────────────────────────────────────────────────────────
# [9] 커리큘럼 (Curriculum) — 험지 난이도 점진적 증가
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class CurriculumCfg:
    if terrain_levels is not None:
        terrain_levels = CurriculumTermCfg(
            func=terrain_levels,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


# ─────────────────────────────────────────────────────────────────────────────
# [10] 장면 (Scene)
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class FourFootSceneCfg(InteractiveSceneCfg):
    """GAE 로봇 + 험지 + 센서 구성"""

    # 로봇
    robot = ROBOT_CFG

    # 험지 지형
    terrain = ROUGH_TERRAIN_CFG

    # 조명
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, angle=75.0),
    )

    # 발 접촉 센서 (4발)
    contact_forces = ContactSensorCfg(
        # NOTE:
        # USD/URDF의 실제 링크는 /Robot/gae/... 구조가 아니라 /Robot/<link_name> 구조다.
        # 기존 경로("{ENV_REGEX_NS}/Robot/gae/.*")는 매칭 결과가 0개여서
        # ContactSensor 초기화 시 parent prim list가 비어 IndexError가 발생했다.
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    # Height Scanner — robocentric 격자 (험지 지면 측정)
    # 로봇 주변 0.8m × 0.6m 범위를 0.1m 간격으로 스캔
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.8, 0.6)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# [11] 최종 환경 설정
# ─────────────────────────────────────────────────────────────────────────────

@configclass
class FourFootRoughEnvCfg(ManagerBasedRLEnvCfg):
    """GAE 4족 로봇 험지 보행 RL 환경"""

    decimation    = 2                       # 물리 dt=0.005s, 정책 dt=0.01s (100Hz)
    episode_length_s = 20.0

    # [핵심] 시뮬레이션 물리 설정 - 멈춤 현상(Frozen) 방지
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
    )

    scene: FourFootSceneCfg = FourFootSceneCfg(
        num_envs=1, # 4096 -> 1 (초기 로딩 속도 향상 및 멈춤 방지)
        env_spacing=2.5,
    )

    observations  = ObservationsCfg()
    actions       = ActionsCfg()
    rewards       = RewardsCfg()
    commands      = CommandsCfg()
    terminations  = TerminationsCfg()
    events        = EventsCfg()
    curriculum    = CurriculumCfg()
