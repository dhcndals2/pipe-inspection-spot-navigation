from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from isaaclab.utils import configclass


@configclass
class FourFootPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """험지 보행을 위한 PPO 설정 (네트워크 더 크게, 학습 길게)"""
    num_steps_per_env     = 48      # decimation=2(100Hz)에 맞춰 rollout 시간(초) 유지
    max_iterations        = 5000    # 더 긴 학습 (험지 난이도 높음)
    save_interval         = 100
    experiment_name       = "four_foot_rough"
    empirical_normalization = True

    policy = RslRlPpoActorCriticCfg(
        init_noise_std      = 0.1, # 0.5 -> 0.1 (초기 발버둥 최소화)
        actor_hidden_dims   = [512, 256, 128],
        critic_hidden_dims  = [512, 256, 128],
        activation          = "elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef       = 1.0,
        use_clipped_value_loss = True,
        clip_param            = 0.2,
        entropy_coef          = 0.01,
        num_learning_epochs   = 5,
        num_mini_batches      = 4,
        learning_rate         = 1.0e-3,
        schedule              = "adaptive",
        gamma                 = 0.99,
        lam                   = 0.95,
        desired_kl            = 0.01,
        max_grad_norm         = 1.0,
    )
