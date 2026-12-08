from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.envs import ViewerCfg, mdp
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from robot_cfg import ROBOT_CFG


FOOT_BODY_NAMES = ["leg_foot", "leg_foot_2", "leg_foot_3", "leg_foot_4"]
THIGH_BODY_NAMES = ["leg_right_thigh", "leg_left_thigh", "leg_right_thigh_2", "leg_left_thigh_2"]


@configclass
class FourFootOfficialFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """IsaacLab 공식 velocity-task 구조를 그대로 사용한 우리 로봇용 분리 환경.

    - 기반: isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg
    - 변경: 로봇/바디명/센서 prim path/지형/명령 범위
    """

    def __post_init__(self):
        super().__post_init__()

        # our robot asset (URDF/USD 선택은 robot_cfg.py의 설정을 따름)
        self.scene.robot = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_link"

        # flat-only baseline (공식 구조는 유지하고 난이도만 낮춤)
        self.scene.terrain.terrain_generator = terrain_gen.TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=10,
            num_cols=20,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
            },
        )
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None

        # body-name alignment for our robot
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = FOOT_BODY_NAMES
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = THIGH_BODY_NAMES
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base_link"]

        # stage-1 stabilization mode:
        # 도메인랜덤화를 크게 줄이고, 먼저 "넘어지지 않고 직진"만 학습.
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # 발 접지 미끄럼 완화를 위해 마찰 상향 (sim 전용).
        self.scene.terrain.physics_material.static_friction = 1.6
        self.scene.terrain.physics_material.dynamic_friction = 1.3

        # 초기 상태를 과도하게 흔들지 않도록 reset 난이도 완화.
        self.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-0.2, 0.2)}
        self.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)

        # 자세 제약 강화: 기울기 보상 + 기울기 종료조건.
        self.rewards.flat_orientation_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.15
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": 0.9},
        )

        # feet-air 보상은 과한 threshold를 낮춰 음수 누적을 줄임.
        self.rewards.feet_air_time.params["threshold"] = 0.12
        self.rewards.feet_air_time.weight = 0.03

        # speed command를 직진 안정화 위주로 제한.
        self.actions.joint_pos.scale = 0.25
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.25)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)
        self.commands.base_velocity.ranges.heading = None

        self.observations.policy.enable_corruption = False

        self.viewer = ViewerCfg(eye=(2.5, 2.5, 1.5), lookat=(0.0, 0.0, 0.3))


@configclass
class FourFootOfficialFlatEnvCfg_PLAY(FourFootOfficialFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
