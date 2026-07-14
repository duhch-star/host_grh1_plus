# PPO training configuration for GRH1-PULS standup task.
# Matches HoST's G1CfgPPO training parameters.

from isaaclab.utils import configclass


@configclass
class GRH1PulsStandupPPOCfg:
    """PPO training config for GRH1-PULS standup."""

    # ── Runner ───────────────────────────────────────────────────
    # These settings are passed to the RSL-RL OnPolicyRunner
    seed = 1
    runner_class_name = "OnPolicyRunner"
    algorithm_class_name = "PPO"
    experiment_name = "grh1_puls_standup"
    run_name = ""
    max_iterations = 12000                   # HoST: 12000 iterations
    save_interval = 500                      # Checkpoint every 500 iter
    resume = False
    load_run = -1                            # -1 = last run
    checkpoint = -1                          # -1 = last checkpoint
    init_at_random_ep_len = True             # HoST: random initial episode length

    # ── Policy network ───────────────────────────────────────────
    init_noise_std = 0.8                     # HoST: 0.8 initial noise
    actor_hidden_dims = [512, 256, 128]      # HoST: 3-layer MLP
    critic_hidden_dims = [512, 256]          # HoST: 2-layer critic
    activation = "elu"

    # ── PPO Algorithm ────────────────────────────────────────────
    # Training hyperparameters
    num_steps_per_env = 50                   # Steps per environment per iteration
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.01                      # HoST: 0.01
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 1.0e-3
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0

    # Smoothness (HoST-specific)
    value_smoothness_coef = 0.1
    smoothness_upper_bound = 1.0
    smoothness_lower_bound = 0.1
