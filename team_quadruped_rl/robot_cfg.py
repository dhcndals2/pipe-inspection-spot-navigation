# robot_cfg.py
# GAE 로봇 Isaac Lab 물리 설정 (STS3215 서보, BNO IMU)
#
# 조인트 목록 (URDF 기준):
#   front_right_hip_joint, front_right_thigh_joint, front_right_calf_joint
#   front_left_hip_joint,  front_left_thigh_joint,  front_left_calf_joint
#   rear_right_hip_joint,  rear_right_thigh_joint,  rear_right_calf_joint
#   rear_left_hip_joint,   rear_left_thigh_joint,   rear_left_calf_joint

from __future__ import annotations
import os

from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg

# ── 경로 설정 ──────────────────────────────────────────────────────────────────
# Docker 내부에서 본 USD 경로
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIM_OPT_USD_PATH = os.path.join(_THIS_DIR, "usd_sim_opt", "robot_no_jetson_sim_opt.usd")
_URDF_PATH = os.path.join(_THIS_DIR, "robot_no_jetson_sim_opt.urdf")
# 우선순위:
# 1) 환경변수 FOUR_FOOT_ASSET_PATH 지정값
# 2) (하위 호환) FOUR_FOOT_USD_PATH 지정값
# 3) 기본: URDF (발 충돌 형상 직접 제어 가능)
_ASSET_PATH = os.environ.get("FOUR_FOOT_ASSET_PATH", os.environ.get("FOUR_FOOT_USD_PATH", _URDF_PATH))

# ── 시뮬레이션 전용 (Sim-Only) PD 게인 ────────────────────────────────────────
# 기존 초강성/초고속 세팅은 미끄럼/진동을 키울 수 있어 약간 완화.
_HIP_STIFFNESS   = 160.0
_HIP_DAMPING     = 14.0
_THIGH_STIFFNESS = 170.0
_THIGH_DAMPING   = 18.0
_CALF_STIFFNESS  = 160.0
_CALF_DAMPING    = 16.0

_RIGID_PROPS = sim_utils.RigidBodyPropertiesCfg(
    disable_gravity=False,
    retain_accelerations=False,
    linear_damping=0.05,   # 0.01 -> 0.05 (수평 미끄럼 억제)
    angular_damping=0.05,  # 0.01 -> 0.05 (기울기 진동 억제)
    max_linear_velocity=1000.0,
    max_angular_velocity=1000.0,
    max_depenetration_velocity=1.0,
)

_COLLISION_PROPS = sim_utils.CollisionPropertiesCfg(
    contact_offset=0.002,
    rest_offset=0.0,
    torsional_patch_radius=0.02,
    min_torsional_patch_radius=0.01,
)

_ARTICULATION_PROPS = sim_utils.ArticulationRootPropertiesCfg(
    enabled_self_collisions=False,
    solver_position_iteration_count=64, # 하이 프리시전 유지
    solver_velocity_iteration_count=4,
    sleep_threshold=0.0,
)

if _ASSET_PATH.lower().endswith(".urdf"):
    _SPAWN_CFG = sim_utils.UrdfFileCfg(
        asset_path=_ASSET_PATH,
        fix_base=False,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        rigid_props=_RIGID_PROPS,
        collision_props=_COLLISION_PROPS,
        articulation_props=_ARTICULATION_PROPS,
        self_collision=False,
        replace_cylinders_with_capsules=False,
        # URDF converter 필수값: 변환 단계에서 기본 joint drive 게인 지정 필요.
        # 실제 제어는 아래 ArticulationCfg.actuators(IdealPDActuatorCfg)가 담당한다.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,
                damping=0.0,
            ),
        ),
    )
else:
    _SPAWN_CFG = sim_utils.UsdFileCfg(
        usd_path=_ASSET_PATH,
        activate_contact_sensors=True,
        rigid_props=_RIGID_PROPS,
        collision_props=_COLLISION_PROPS,
        articulation_props=_ARTICULATION_PROPS,
    )

ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=_SPAWN_CFG,
    init_state=ArticulationCfg.InitialStateCfg(
        # z=0.18: 소환 높이를 올려서 발이 지면을 파고드는 explosive penetration 방지
        # 실제 발 구 반지름(0.015)을 고려한 여유 높이
        pos=(0.0, 0.0, 0.20),
        joint_pos={
            # ── Hip (abduction/adduction) ─────────────────────────────────────
            # 앞발: front_right_hip rpy="1.5708 -0 1.5708"  (X=+π/2)
            #       양수 = 바깥, 음수 = 안쪽
            # 뒷발: rear_right_hip  rpy="-1.5708 0 1.5708" (X=-π/2, 반전!)
            #       양수 = 안쪽, 음수 = 바깥 ← 부호를 앞발과 반대로 줘야 함
            "front_right_hip_joint": -0.15,  # 오른쪽 바깥
            "front_left_hip_joint":   0.15,  # 왼쪽 바깥
            "rear_right_hip_joint":  -0.15,  # 오른쪽 바깥 (부호 수정: +0.15→-0.15)
            "rear_left_hip_joint":    0.15,  # 왼쪽 바깥  (부호 수정: -0.15→+0.15)

            # ── Thigh (sagittal) ──────────────────────────────────────────────
            # 앞발: front_right_thigh rpy="1.5708 -0.349066 1.5708"   (X=+π/2)
            #       양수 = 앞으로(무릎이 앞쪽 아래로)
            # 뒷발: rear_right_thigh  rpy="-1.5708 0.349066 -1.5708" (X=-π/2, 반전!)
            #       양수 = 뒤로(다리가 뒤로 뻗어버림) ← 부호를 반전해야 함
            "front_right_thigh_joint":  0.7,  # 앞 오른 무릎 굽힘
            "front_left_thigh_joint":  -0.7,  # 앞 왼  무릎 굽힘
            "rear_right_thigh_joint":   0.7,  # 뒤 오른 무릎 굽힘 (방향 보정: -0.7→0.7)
            "rear_left_thigh_joint":   -0.7,  # 뒤 왼  무릎 굽힘 (방향 보정:  0.7→-0.7)

            # ── Calf (knee) ───────────────────────────────────────────────────
            # 앞 calf:  rpy="3.14159  0  2.79253"  → lower=0.0,  upper=2.0944
            # 뒷 calf:  rpy="-3.14159 0  2.79253" → lower=0.0,  upper=2.0944
            # 부호 구조가 동일하므로 앞뒤 동일 부호 OK
            "front_right_calf_joint":  1.0,
            "front_left_calf_joint":  -1.0,
            "rear_right_calf_joint":   1.0,
            "rear_left_calf_joint":   -1.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Hip 관절 (abduction/adduction, ±45도)
        "hip_actuators": IdealPDActuatorCfg(
            joint_names_expr=[
                "front_right_hip_joint", "front_left_hip_joint",
                "rear_right_hip_joint",  "rear_left_hip_joint",
            ],
            effort_limit=60.0,   # 100 -> 60 (과도한 미끄럼 유발 토크 완화)
            velocity_limit=16.0, # 30  -> 16 (과도한 스윙 완화)
            stiffness=_HIP_STIFFNESS,
            damping=_HIP_DAMPING,
        ),
        # Thigh 관절 (전후 방향, ±~110도)
        "thigh_actuators": IdealPDActuatorCfg(
            joint_names_expr=[
                "front_right_thigh_joint", "front_left_thigh_joint",
                "rear_right_thigh_joint",  "rear_left_thigh_joint",
            ],
            effort_limit=60.0,
            velocity_limit=16.0,
            stiffness=_THIGH_STIFFNESS,
            damping=_THIGH_DAMPING,
        ),
        # Calf 관절 (무릎, ±120도)
        "calf_actuators": IdealPDActuatorCfg(
            joint_names_expr=[
                "front_right_calf_joint", "front_left_calf_joint",
                "rear_right_calf_joint",  "rear_left_calf_joint",
            ],
            effort_limit=60.0,
            velocity_limit=16.0,
            stiffness=_CALF_STIFFNESS,
            damping=_CALF_DAMPING,
        ),
    },
)
