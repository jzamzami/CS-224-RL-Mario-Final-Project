# from pathlib import Path

# import csv
# import matplotlib.pyplot as plt
# import numpy as np
# import torch

# from algorithms.models import (
#     PPOModel,
#     SeparateValueNetwork,
# )

# from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG

# from algorithms.separate_storages import (
#     SeparateRolloutStorage,
# )

# from agent import ACTIONS, SeparateDCPGPolicy, save_separate_policy

# from mario.mario_env import (
#     DEVICE,
#     make_env,
#     play_game,
#     seed_everything,
# )


# # --------------------------------------------------
# # Configuration
# # --------------------------------------------------

# SEEDS = [2,3,4]

# TOTAL_ENV_STEPS = 1_000_000

# NUM_STEPS = 256
# NUM_UPDATES = TOTAL_ENV_STEPS // NUM_STEPS

# GAMMA = 0.999
# GAE_LAMBDA = 0.95

# PPO_EPOCH = 3
# NUM_MINI_BATCH = 64

# LR = 1e-4
# ENTROPY_COEF = 0.05
# MAX_GRAD_NORM = 0.5

# BUFFER_SIZE = 32

# AUX_EPOCH = 6
# AUX_FREQ = 32
# AUX_NUM_MINI_BATCH = 4

# CLIP_PARAM = 0.2

# EVAL_EVERY = 5_000
# SNAPSHOT_EVERY = 10_000


# # --------------------------------------------------
# # Optimizer diagnostics
# # --------------------------------------------------

# def get_optimizer_statistics(metrics):

#     stats = metrics["optimizer_stats"]

#     attempted = sum(
#         item["attempted"] for item in stats.values()
#     )

#     applied = sum(
#         item["applied"] for item in stats.values()
#     )

#     skipped_loss = sum(
#         item["skipped_loss"] for item in stats.values()
#     )

#     skipped_grad = sum(
#         item["skipped_grad"] for item in stats.values()
#     )

#     skipped_no_grad = sum(
#         item["skipped_no_grad"] for item in stats.values()
#     )

#     skipped_norm = sum(
#         item["skipped_norm"] for item in stats.values()
#     )

#     total_skipped = (
#         skipped_loss
#         + skipped_grad
#         + skipped_no_grad
#         + skipped_norm
#     )

#     return {
#         "attempted": attempted,
#         "applied": applied,
#         "skipped_loss": skipped_loss,
#         "skipped_grad": skipped_grad,
#         "skipped_no_grad": skipped_no_grad,
#         "skipped_norm": skipped_norm,
#         "total_skipped": total_skipped,
#     }


# # --------------------------------------------------
# # Training
# # --------------------------------------------------

# def train(seed):

#     seed_everything(seed)

#     out_dir = Path("submission_separate_dcpg") / f"seed_{seed}"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     score_steps = []
#     scores = []
#     evaluation_records = []

#     device = torch.device(DEVICE)

#     env = make_env(
#         start="1-1",
#         one_stage=False,
#         actions=ACTIONS,
#         shaped=True,
#     )

#     try:

#         obs, info = env.reset()

#         obs_shape = (4, 64, 84)
#         num_actions = len(ACTIONS)

#         # --------------------------------------------------
#         # Networks
#         # --------------------------------------------------

#         actor_critic = PPOModel(
#             obs_shape,
#             num_actions,
#             shared=True,
#         ).to(device)

#         separate_value_network = SeparateValueNetwork(
#             obs_shape,
#             num_actions,
#         ).to(device)

#         # --------------------------------------------------
#         # Separate DCPG
#         # --------------------------------------------------

#         agent = SeparateDCPG(
#             actor_critic=actor_critic,
#             separate_value_network=separate_value_network,

#             clip_param=CLIP_PARAM,
#             ppo_epoch=PPO_EPOCH,
#             num_mini_batch=NUM_MINI_BATCH,

#             entropy_coef=ENTROPY_COEF,
#             lr=LR,
#             eps=1e-5,
#             max_grad_norm=MAX_GRAD_NORM,

#             buffer_size=BUFFER_SIZE,
#             aux_epoch=AUX_EPOCH,
#             aux_freq=AUX_FREQ,
#             aux_num_mini_batch=AUX_NUM_MINI_BATCH,

#             policy_dist_coef=1.0,
#             value_dist_coef=1.0,

#             device=device,
#         )

#         # --------------------------------------------------
#         # Rollout storage
#         # --------------------------------------------------

#         rollouts = SeparateRolloutStorage(
#             NUM_STEPS,
#             1,
#             obs_shape,
#             device,
#         )

#         obs = np.asarray(obs)

#         rollouts.obs[0].copy_(
#             torch.as_tensor(
#                 obs,
#                 device=device,
#             ).unsqueeze(0)
#         )

#         rollouts.prev_actions[0].zero_()

#         # --------------------------------------------------
#         # Evaluation and checkpoint intervals
#         # --------------------------------------------------

#         next_eval_step = EVAL_EVERY
#         next_snapshot_step = SNAPSHOT_EVERY

#         best_score = float("-inf")

#         # --------------------------------------------------
#         # Training loop
#         # --------------------------------------------------

#         for step in range(1, NUM_UPDATES + 1):

#             for rollout_step in range(NUM_STEPS):

#                 state = rollouts.obs[rollout_step]

#                 previous_action = rollouts.prev_actions[
#                     rollout_step
#                 ]

#                 # --------------------------------------------------
#                 # Select action and calculate both values
#                 # --------------------------------------------------

#                 with torch.no_grad():

#                     actions, action_log_probs, values_theta = (
#                         actor_critic.act(
#                             state,
#                             previous_action,
#                         )
#                     )

#                     values_phi = (
#                         separate_value_network.forward_critic(
#                             state,
#                             previous_action,
#                         )["value"]
#                     )

#                 action = int(actions.item())

#                 # --------------------------------------------------
#                 # Environment interaction
#                 # --------------------------------------------------

#                 next_obs, reward, terminated, truncated, info = (
#                     env.step(action)
#                 )

#                 done = terminated or truncated

#                 next_obs = np.asarray(next_obs)

#                 # Reset only when the environment episode ends.

#                 if terminated or truncated:

#                     next_obs, info = env.reset()

#                     next_obs = np.asarray(next_obs)

#                     next_prev_action = 0

#                 else:

#                     next_prev_action = action

#                 mask = torch.tensor(
#                     [[0.0 if done else 1.0]],
#                     dtype=torch.float32,
#                     device=device,
#                 )

#                 # --------------------------------------------------
#                 # Store transition
#                 # --------------------------------------------------

#                 rollouts.insert(
#                     obs=torch.as_tensor(
#                         next_obs,
#                         device=device,
#                     ).unsqueeze(0),

#                     actions=actions,

#                     action_log_probs=action_log_probs,

#                     rewards=torch.tensor(
#                         [[reward]],
#                         dtype=torch.float32,
#                         device=device,
#                     ),

#                     value_preds_theta=values_theta,

#                     value_preds_phi=values_phi,

#                     masks=mask,
#                 )

#                 rollouts.prev_actions[
#                     rollout_step + 1
#                 ].fill_(next_prev_action)

#             # --------------------------------------------------
#             # Bootstrap both value networks
#             # --------------------------------------------------

#             with torch.no_grad():

#                 next_state = rollouts.obs[-1]
#                 next_prev = rollouts.prev_actions[-1]

#                 next_value_theta = (
#                     actor_critic.forward_critic(
#                         next_state,
#                         next_prev,
#                     )["value"]
#                 )

#                 next_value_phi = (
#                     separate_value_network.forward_critic(
#                         next_state,
#                         next_prev,
#                     )["value"]
#                 )

#             # --------------------------------------------------
#             # Calculate separate GAE returns
#             # --------------------------------------------------

#             rollouts.compute_returns(
#                 next_value_theta,
#                 next_value_phi,
#                 GAMMA,
#                 GAE_LAMBDA,
#             )

#             rollouts.compute_advantages()

#             # --------------------------------------------------
#             # Value-target diagnostics
#             # --------------------------------------------------

#             returns_theta = rollouts.returns_theta.detach()
#             returns_phi = rollouts.returns_phi.detach()

#             if not torch.isfinite(returns_theta).all():
#                 raise FloatingPointError(
#                     "Non-finite original value targets in rollouts"
#                 )

#             if not torch.isfinite(returns_phi).all():
#                 raise FloatingPointError(
#                     "Non-finite separate value targets in rollouts"
#                 )

#             theta_mean = returns_theta.mean().item()
#             theta_std = returns_theta.std(unbiased=False).item()

#             phi_mean = returns_phi.mean().item()
#             phi_std = returns_phi.std(unbiased=False).item()

#             phi_max = returns_phi.abs().max().item()

#             # --------------------------------------------------
#             # Separate DCPG update
#             # --------------------------------------------------

#             metrics = agent.update(rollouts)

#             rollouts.after_update()

#             env_steps = step * NUM_STEPS

#             # --------------------------------------------------
#             # Logging
#             # --------------------------------------------------

#             if step % 10 == 0:

#                 optimizer_stats = get_optimizer_statistics(metrics)

#                 print(
#                     f"Update {step} | "
#                     f"Environment steps: {env_steps} | "
#                     f"Action loss: {metrics['action_loss']:.4f} | "
#                     f"Policy entropy: {metrics['dist_entropy']:.4f} | "
#                     f"Separate value loss: "
#                     f"{metrics['separate_value_loss']:.4f} | "
#                     f"Aux value loss: "
#                     f"{metrics['value_loss']:.4f} | "
#                     f"Policy KL: "
#                     f"{metrics['policy_dist']:.6f} | "
#                     f"Optimizer updates: "
#                     f"{optimizer_stats['applied']}/"
#                     f"{optimizer_stats['attempted']} | "
#                     f"Skipped: "
#                     f"{optimizer_stats['total_skipped']}",
#                     flush=True,
#                 )

#                 print(
#                     f"Value targets | "
#                     f"Theta mean/std: "
#                     f"{theta_mean:.3f}/{theta_std:.3f} | "
#                     f"Phi mean/std: "
#                     f"{phi_mean:.3f}/{phi_std:.3f} | "
#                     f"Phi max abs: {phi_max:.3f}",
#                     flush=True,
#                 )

#             # --------------------------------------------------
#             # Evaluation
#             # --------------------------------------------------

#             if env_steps >= next_eval_step:

#                 policy = SeparateDCPGPolicy(
#                     actor_critic,
#                     ACTIONS,
#                 )

#                 with torch.no_grad():

#                     result = play_game(
#                         policy,
#                         ACTIONS,
#                     )

#                 actor_critic.train()

#                 game_score = result["game_score"]

#                 print(
#                     f"\nEvaluation at {env_steps} environment steps:\n"
#                     f"Stages cleared: {result['stages_cleared']}\n"
#                     f"Last stage: {result['last_stage']}\n"
#                     f"Score: {game_score}\n"
#                     f"Max X: {result['max_x']}\n"
#                     f"Game steps: {result['steps']}\n",
#                     flush=True,
#                 )

#                 score_steps.append(env_steps)
#                 scores.append(game_score)

#                 evaluation_records.append({
#                     "environment_steps": env_steps,
#                     "game_score": game_score,
#                     "stages_cleared": result["stages_cleared"],
#                     "last_stage": result["last_stage"],
#                     "max_x": result["max_x"],
#                     "game_steps": result["steps"],
#                 })

#                 # --------------------------------------------------
#                 # Save evaluation results
#                 # --------------------------------------------------

#                 with open(
#                     out_dir / "scores.csv",
#                     "w",
#                     newline="",
#                 ) as file:

#                     writer = csv.writer(file)

#                     writer.writerow([
#                         "environment_steps",
#                         "game_score",
#                         "stages_cleared",
#                         "last_stage",
#                         "max_x",
#                         "game_steps",
#                     ])

#                     for record in evaluation_records:

#                         writer.writerow([
#                             record["environment_steps"],
#                             record["game_score"],
#                             record["stages_cleared"],
#                             record["last_stage"],
#                             record["max_x"],
#                             record["game_steps"],
#                         ])

#                 # --------------------------------------------------
#                 # Save best checkpoint
#                 # --------------------------------------------------

#                 if game_score > best_score:

#                     best_score = game_score

#                     save_separate_policy(
#                         actor_critic,
#                         separate_value_network,
#                         out_dir / "best.pt",
#                         ACTIONS,
#                     )

#                 # --------------------------------------------------
#                 # Plot score against environment steps
#                 # --------------------------------------------------

#                 plt.figure(figsize=(9, 5))

#                 plt.plot(
#                     score_steps,
#                     scores,
#                     marker="o",
#                     label="Game score",
#                 )

#                 plt.xlabel("Environment Steps")
#                 plt.ylabel("Game Score")
#                 plt.title(f"Separate DCPG - Seed {seed}")
#                 plt.grid(True)
#                 plt.legend()
#                 plt.tight_layout()

#                 plt.savefig(
#                     out_dir / "score_vs_environment_steps.png"
#                 )

#                 plt.close()

#                 next_eval_step += EVAL_EVERY

#             # --------------------------------------------------
#             # Checkpoints
#             # --------------------------------------------------

#             if env_steps >= next_snapshot_step:

#                 save_separate_policy(
#                     actor_critic,
#                     separate_value_network,
#                     out_dir / f"step_{env_steps:07d}.pt",
#                     ACTIONS,
#                 )

#                 next_snapshot_step += SNAPSHOT_EVERY

#             # --------------------------------------------------
#             # Progress
#             # --------------------------------------------------

#             if step % 10 == 0:

#                 print(
#                     f"Completed environment steps: "
#                     f"{env_steps}/{TOTAL_ENV_STEPS}",
#                     flush=True,
#                 )

#         # --------------------------------------------------
#         # Final checkpoint
#         # --------------------------------------------------

#         save_separate_policy(
#             actor_critic,
#             separate_value_network,
#             out_dir / "final.pt",
#             ACTIONS,
#         )

#         print(
#             "Saved:",
#             (out_dir / "final.pt").resolve(),
#         )

#     finally:

#         env.close()

#     return score_steps, scores


# # --------------------------------------------------
# # Combined results across seeds
# # --------------------------------------------------

# def plot_all_seeds(results):

#     output_dir = Path("submission_separate_dcpg")
#     output_dir.mkdir(parents=True, exist_ok=True)

#     if len(results) == 0:
#         raise ValueError("No training results were returned.")

#     steps = results[0][0]

#     for result in results[1:]:

#         if result[0] != steps:
#             raise ValueError(
#                 "Evaluation steps do not match across seeds."
#             )

#     all_scores = np.array([
#         result[1] for result in results
#     ])

#     mean_scores = np.mean(all_scores, axis=0)
#     std_scores = np.std(all_scores, axis=0)

#     # --------------------------------------------------
#     # Save combined results
#     # --------------------------------------------------

#     with open(
#         output_dir / "combined_scores.csv",
#         "w",
#         newline="",
#     ) as file:

#         writer = csv.writer(file)

#         writer.writerow([
#             "environment_steps",
#             *[f"seed_{seed}" for seed in SEEDS],
#             "mean_score",
#             "std_score",
#         ])

#         for i, step in enumerate(steps):

#             writer.writerow([
#                 step,
#                 *all_scores[:, i],
#                 mean_scores[i],
#                 std_scores[i],
#             ])

#     # --------------------------------------------------
#     # Plot all seeds and their average
#     # --------------------------------------------------

#     plt.figure(figsize=(10, 6))

#     for i, seed in enumerate(SEEDS):

#         plt.plot(
#             steps,
#             all_scores[i],
#             marker="o",
#             alpha=0.5,
#             label=f"Seed {seed}",
#         )

#     plt.plot(
#         steps,
#         mean_scores,
#         marker="o",
#         linewidth=2.5,
#         label="Mean score",
#     )

#     plt.fill_between(
#         steps,
#         mean_scores - std_scores,
#         mean_scores + std_scores,
#         alpha=0.2,
#         label="Standard deviation",
#     )

#     plt.xlabel("Environment Steps")
#     plt.ylabel("Game Score")
#     plt.title("Separate DCPG - Performance Across Multiple Seeds")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()

#     plt.savefig(
#         output_dir / "combined_score_vs_environment_steps.png"
#     )

#     plt.close()


# # --------------------------------------------------
# # Main
# # --------------------------------------------------

# if __name__ == "__main__":

#     results = []

#     for seed in SEEDS:

#         print(f"\nStarting Separate DCPG with seed {seed}\n")

#         result = train(seed)
#         results.append(result)

#     plot_all_seeds(results)

#     print("\nAll training runs completed.")

# from pathlib import Path
# import csv
# import math
# import time

# import matplotlib.pyplot as plt
# import numpy as np
# import torch

# from algorithms.models import PPOModel, SeparateValueNetwork
# from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG
# from algorithms.separate_storages import SeparateRolloutStorage
# from agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
# from ddqn import DDQNAgent
# from mario.mario_env import DEVICE, make_env, play_game, current_life, seed_everything, validate_actions


# # ---------------------------------------------------------------------
# # Experiment configuration
# # ---------------------------------------------------------------------
# SEEDS = [2, 3, 4]
# TOTAL_ENV_STEPS = 1_000_000       # aggregate steps across all parallel environments
# NUM_ENVS = 8
# ROLLOUT_STEPS = 256               # per environment
# GAMMA = 0.999
# GAE_LAMBDA = 0.95

# PPO_EPOCHS = 3
# MINI_BATCH_SIZE = 64
# # 8 envs * 256 steps = 2048 samples; 2048 / 64 = 32 minibatches.
# PPO_NUM_MINI_BATCH = (NUM_ENVS * ROLLOUT_STEPS) // MINI_BATCH_SIZE

# LR = 5e-4
# ADAM_EPS = 1e-5
# ENTROPY_COEF = 0.05
# MAX_GRAD_NORM = 0.5
# CLIP_PARAM = 0.2
# VALUE_DIST_COEF = 1.0
# POLICY_DIST_COEF = 1.0

# BUFFER_SIZE = 32
# N_PI = 32                       # policy rollouts between auxiliary phases
# AUX_FREQ = N_PI
# AUX_EPOCHS = 6
# AUX_NUM_MINI_BATCH = 16

# NORMALIZE_REWARD = True
# REWARD_NORM_CLIP = 10.0
# PRETRAINED_PATH = Path("pretrained.pt")
# START = "1-1"
# ONE_STAGE = False
# EVAL_EVERY = 50_000
# SNAPSHOT_EVERY = 100_000
# OUT_DIR = Path("submission_separate_dcpg")
# OBS_SHAPE = (4, 64, 84)


# class RewardNormalizer:
#     """Normalize rewards by the running standard deviation of discounted returns."""
#     def __init__(self, num_envs, gamma, clip=10.0):
#         self.ret = np.zeros(num_envs, dtype=np.float64)
#         self.gamma = gamma
#         self.clip = clip
#         self.mean = 0.0
#         self.var = 1.0
#         self.count = 1e-4

#     def __call__(self, rewards, episode_done):
#         self.ret = self.ret * self.gamma + rewards
#         batch_mean = self.ret.mean()
#         batch_var = self.ret.var()
#         batch_count = len(self.ret)
#         delta = batch_mean - self.mean
#         total = self.count + batch_count
#         self.mean += delta * batch_count / total
#         self.var = (
#             self.var * self.count
#             + batch_var * batch_count
#             + delta * delta * self.count * batch_count / total
#         ) / total
#         self.count = total
#         self.ret[episode_done] = 0.0
#         return np.clip(rewards / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


# def load_pretrained_actions(path):
#     if not path.is_file():
#         repo_checkpoint = Path(__file__).resolve().parent.parent / path.name
#         if repo_checkpoint.is_file():
#             path = repo_checkpoint
#         else:
#             raise FileNotFoundError(
#                 f"Could not find {PRETRAINED_PATH} in the working directory or repository root."
#             )
#     checkpoint = torch.load(path, map_location="cpu", weights_only=True)
#     if "online_state_dict" not in checkpoint or "actions" not in checkpoint:
#         raise ValueError("pretrained.pt is not the expected DDQN checkpoint.")
#     actions = validate_actions(checkpoint["actions"])
#     if int(checkpoint["action_dim"]) != len(actions):
#         raise ValueError("Checkpoint action_dim does not match its saved action list.")
#     if len(actions) != 7:
#         raise ValueError(f"Expected the pretrained Mario checkpoint's 7 actions; found {len(actions)}.")
#     return checkpoint, actions


# def initialize_from_ddqn(actor_critic, separate_value_network, checkpoint):
#     state = checkpoint["online_state_dict"]
#     actor_critic.encoder.load_ddqn_pretrained(state)
#     separate_value_network.encoder.load_ddqn_pretrained(state)
#     print("Initialized both Separate DCPG encoders from pretrained DDQN CNN + first FC layer.", flush=True)
#     print("Actor, critic, and separate-value output heads retain fresh initialization.", flush=True)


# def optimizer_summary(metrics):
#     stats = metrics["optimizer_stats"]
#     attempted = sum(x["attempted"] for x in stats.values())
#     applied = sum(x["applied"] for x in stats.values())
#     skipped = sum(
#         x[k] for x in stats.values()
#         for k in ("skipped_loss", "skipped_grad", "skipped_no_grad", "skipped_norm")
#     )
#     return applied, attempted, skipped


# def write_scores(path, records):
#     fields = ["environment_steps", "game_score", "stages_cleared", "last_stage", "max_x", "game_steps"]
#     with open(path, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=fields)
#         writer.writeheader()
#         writer.writerows(records)


# def train(seed):
#     seed_everything(seed)
#     device = torch.device(DEVICE)
#     out_dir = OUT_DIR / f"seed_{seed}"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     checkpoint, actions = load_pretrained_actions(PRETRAINED_PATH)
#     num_actions = len(actions)

#     # Independent Mario instances. Synchronous stepping keeps the implementation simple
#     # and avoids subprocess/CUDA interactions on the cluster.
#     envs = [
#         make_env(start=START, one_stage=ONE_STAGE, actions=actions, shaped=True)
#         for _ in range(NUM_ENVS)
#     ]

#     try:
#         reset_results = [env.reset() for env in envs]
#         obs = np.stack([np.asarray(x[0]) for x in reset_results])
#         prev_actions = np.zeros(NUM_ENVS, dtype=np.int64)

#         actor_critic = PPOModel(OBS_SHAPE, num_actions, shared=True).to(device)
#         separate_value_network = SeparateValueNetwork(OBS_SHAPE, num_actions).to(device)
#         initialize_from_ddqn(actor_critic, separate_value_network, checkpoint)

#         agent = SeparateDCPG(
#             actor_critic=actor_critic,
#             separate_value_network=separate_value_network,
#             clip_param=CLIP_PARAM,
#             ppo_epoch=PPO_EPOCHS,
#             num_mini_batch=PPO_NUM_MINI_BATCH,
#             entropy_coef=ENTROPY_COEF,
#             lr=LR,
#             eps=ADAM_EPS,
#             max_grad_norm=MAX_GRAD_NORM,
#             buffer_size=BUFFER_SIZE,
#             aux_epoch=AUX_EPOCHS,
#             aux_freq=AUX_FREQ,
#             aux_num_mini_batch=AUX_NUM_MINI_BATCH,
#             policy_dist_coef=POLICY_DIST_COEF,
#             value_dist_coef=VALUE_DIST_COEF,
#             device=device,
#         )

#         rollouts = SeparateRolloutStorage(ROLLOUT_STEPS, NUM_ENVS, OBS_SHAPE, device)
#         rollouts.obs[0].copy_(torch.as_tensor(obs, dtype=torch.uint8, device=device))
#         rollouts.prev_actions[0, :, 0].copy_(torch.as_tensor(prev_actions, device=device))

#         reward_normalizer = RewardNormalizer(NUM_ENVS, GAMMA, REWARD_NORM_CLIP) if NORMALIZE_REWARD else None
#         episode_returns = np.zeros(NUM_ENVS, dtype=np.float64)
#         episode_count = 0
#         evaluation_records = []
#         score_steps, scores = [], []
#         best_score = float("-inf")
#         next_eval = EVAL_EVERY
#         next_snapshot = SNAPSHOT_EVERY
#         total_updates = math.ceil(TOTAL_ENV_STEPS / (NUM_ENVS * ROLLOUT_STEPS))
#         start_time = time.time()

#         print(
#             f"Seed {seed}: {NUM_ENVS} envs, rollout={ROLLOUT_STEPS}, "
#             f"batch={NUM_ENVS * ROLLOUT_STEPS}, minibatch={MINI_BATCH_SIZE}, "
#             f"PPO minibatches={PPO_NUM_MINI_BATCH}, LR={LR}, reward_norm={NORMALIZE_REWARD}",
#             flush=True,
#         )

#         for update in range(1, total_updates + 1):
#             for t in range(ROLLOUT_STEPS):
#                 state = rollouts.obs[t]
#                 previous_action = rollouts.prev_actions[t]
#                 with torch.no_grad():
#                     action_tensor, log_probs, values_theta = actor_critic.act(state, previous_action)
#                     values_phi = separate_value_network.forward_critic(state, previous_action)["value"]

#                 action_np = action_tensor.squeeze(-1).cpu().numpy().astype(np.int64)
#                 next_obs_list = []
#                 raw_rewards = np.zeros(NUM_ENVS, dtype=np.float32)
#                 episode_done = np.zeros(NUM_ENVS, dtype=bool)
#                 value_done = np.zeros(NUM_ENVS, dtype=bool)
#                 next_prev = action_np.copy()

#                 for i, env in enumerate(envs):
#                     life_before = current_life(env)
#                     next_ob, reward, terminated, truncated, info = env.step(int(action_np[i]))
#                     life_after = current_life(env)
#                     done = bool(terminated or truncated)
#                     life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
#                     raw_rewards[i] = float(reward)
#                     episode_returns[i] += float(reward)
#                     episode_done[i] = done
#                     value_done[i] = done or life_lost

#                     if done:
#                         episode_count += 1
#                         print(
#                             f"Episode {episode_count} | seed={seed} | env={i} | "
#                             f"raw_return={episode_returns[i]:.1f} | score={int(info.get('score', 0))}",
#                             flush=True,
#                         )
#                         episode_returns[i] = 0.0
#                         next_ob, _ = env.reset()
#                         next_prev[i] = 0
#                     next_obs_list.append(np.asarray(next_ob))

#                 next_obs = np.stack(next_obs_list)
#                 train_rewards = reward_normalizer(raw_rewards, episode_done) if reward_normalizer else raw_rewards
#                 masks = torch.as_tensor((~value_done).astype(np.float32).reshape(NUM_ENVS, 1), device=device)

#                 rollouts.insert(
#                     obs=torch.as_tensor(next_obs, dtype=torch.uint8, device=device),
#                     actions=action_tensor,
#                     action_log_probs=log_probs,
#                     rewards=torch.as_tensor(train_rewards.reshape(NUM_ENVS, 1), dtype=torch.float32, device=device),
#                     value_preds_theta=values_theta,
#                     value_preds_phi=values_phi,
#                     masks=masks,
#                 )
#                 rollouts.prev_actions[t + 1, :, 0].copy_(torch.as_tensor(next_prev, device=device))
#                 obs, prev_actions = next_obs, next_prev

#             with torch.no_grad():
#                 next_state = rollouts.obs[-1]
#                 next_prev_tensor = rollouts.prev_actions[-1]
#                 next_value_theta = actor_critic.forward_critic(next_state, next_prev_tensor)["value"]
#                 next_value_phi = separate_value_network.forward_critic(next_state, next_prev_tensor)["value"]

#             rollouts.compute_returns(next_value_theta, next_value_phi, GAMMA, GAE_LAMBDA)
#             rollouts.compute_advantages()

#             for name, targets in (("theta", rollouts.returns_theta), ("phi", rollouts.returns_phi)):
#                 if not torch.isfinite(targets).all():
#                     raise FloatingPointError(f"Non-finite {name} return targets at update {update}")

#             metrics = agent.update(rollouts)
#             rollouts.after_update()
#             env_steps = min(update * NUM_ENVS * ROLLOUT_STEPS, TOTAL_ENV_STEPS)

#             if update % 10 == 0:
#                 applied, attempted, skipped = optimizer_summary(metrics)
#                 elapsed = max(time.time() - start_time, 1e-6)
#                 print(
#                     f"Update {update}/{total_updates} | env_steps={env_steps} | "
#                     f"policy_loss={metrics['action_loss']:.5f} | entropy={metrics['dist_entropy']:.4f} | "
#                     f"separate_value_loss={metrics['separate_value_loss']:.3f} | "
#                     f"aux_value_loss={metrics['value_loss']:.3f} | KL={metrics['policy_dist']:.6f} | "
#                     f"optimizer={applied}/{attempted} | skipped={skipped} | "
#                     f"steps_per_sec={env_steps / elapsed:.1f}",
#                     flush=True,
#                 )

#             if env_steps >= next_eval:
#                 policy = SeparateDCPGPolicy(actor_critic, actions)
#                 result = play_game(policy, actions)
#                 actor_critic.train()
#                 record = {
#                     "environment_steps": env_steps,
#                     "game_score": result["game_score"],
#                     "stages_cleared": result["stages_cleared"],
#                     "last_stage": result["last_stage"],
#                     "max_x": result["max_x"],
#                     "game_steps": result["steps"],
#                 }
#                 evaluation_records.append(record)
#                 score_steps.append(env_steps)
#                 scores.append(result["game_score"])
#                 write_scores(out_dir / "scores.csv", evaluation_records)
#                 print(
#                     f"\nEvaluation at {env_steps}: score={result['game_score']} | "
#                     f"stages={result['stages_cleared']} | last={result['last_stage']} | "
#                     f"max_x={result['max_x']} | steps={result['steps']}\n",
#                     flush=True,
#                 )
#                 if result["game_score"] > best_score:
#                     best_score = result["game_score"]
#                     save_separate_policy(actor_critic, separate_value_network, out_dir / "best.pt", actions)
#                 plt.figure(figsize=(9, 5))
#                 plt.plot(score_steps, scores, marker="o", label="Game score")
#                 plt.xlabel("Environment steps")
#                 plt.ylabel("Game score")
#                 plt.title(f"Separate DCPG - seed {seed}")
#                 plt.grid(True)
#                 plt.legend()
#                 plt.tight_layout()
#                 plt.savefig(out_dir / "score_vs_environment_steps.png")
#                 plt.close()
#                 next_eval += EVAL_EVERY

#             if env_steps >= next_snapshot:
#                 save_separate_policy(actor_critic, separate_value_network,
#                                      out_dir / f"step_{env_steps:07d}.pt", actions)
#                 next_snapshot += SNAPSHOT_EVERY

#         save_separate_policy(actor_critic, separate_value_network, out_dir / "final.pt", actions)
#         print(f"Saved {(out_dir / 'final.pt').resolve()}", flush=True)
#         return score_steps, scores
#     finally:
#         for env in envs:
#             env.close()


# def plot_all_seeds(results):
#     if not results:
#         return
#     output_dir = OUT_DIR
#     output_dir.mkdir(parents=True, exist_ok=True)
#     steps = results[0][0]
#     if any(result[0] != steps for result in results[1:]):
#         print("Skipping combined plot: evaluation steps differ between seeds.", flush=True)
#         return
#     all_scores = np.asarray([result[1] for result in results], dtype=np.float64)
#     mean_scores = all_scores.mean(axis=0)
#     std_scores = all_scores.std(axis=0)
#     with open(output_dir / "combined_scores.csv", "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(["environment_steps", *[f"seed_{s}" for s in SEEDS], "mean_score", "std_score"])
#         for i, step in enumerate(steps):
#             writer.writerow([step, *all_scores[:, i], mean_scores[i], std_scores[i]])
#     plt.figure(figsize=(10, 6))
#     for i, seed in enumerate(SEEDS):
#         plt.plot(steps, all_scores[i], marker="o", alpha=0.5, label=f"Seed {seed}")
#     plt.plot(steps, mean_scores, marker="o", linewidth=2.5, label="Mean score")
#     plt.fill_between(steps, mean_scores - std_scores, mean_scores + std_scores, alpha=0.2, label="Std")
#     plt.xlabel("Environment steps")
#     plt.ylabel("Game score")
#     plt.title("Separate DCPG - multiple seeds")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig(output_dir / "combined_score_vs_environment_steps.png")
#     plt.close()


# if __name__ == "__main__":
#     results = []
#     for seed in SEEDS:
#         print(f"\nStarting Separate DCPG | seed={seed}\n", flush=True)
#         results.append(train(seed))
#     plot_all_seeds(results)
#     print("\nAll Separate DCPG training runs completed.", flush=True)

# from pathlib import Path
# import csv
# import math
# import time

# import matplotlib.pyplot as plt
# import numpy as np
# import torch

# from algorithms.models import PPOModel, SeparateValueNetwork
# from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG
# from algorithms.separate_storages import SeparateRolloutStorage
# from agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
# from ddqn import DDQNAgent
# from mario.mario_env import DEVICE, make_env, play_game, current_life, seed_everything, validate_actions


# # ---------------------------------------------------------------------
# # Experiment configuration
# # ---------------------------------------------------------------------
# SEEDS = [2, 3, 4]
# TOTAL_ENV_STEPS = 5_000_000       # aggregate steps across all parallel environments
# NUM_ENVS = 8
# ROLLOUT_STEPS = 256               # per environment
# GAMMA = 0.999
# GAE_LAMBDA = 0.95

# PPO_EPOCHS = 3
# MINI_BATCH_SIZE = 256
# # 8 envs * 256 steps = 2048 samples; 2048 / 256 = 8 minibatches.
# PPO_NUM_MINI_BATCH = (NUM_ENVS * ROLLOUT_STEPS) // MINI_BATCH_SIZE

# LR = 5e-4
# ADAM_EPS = 1e-5
# ENTROPY_COEF = 0.05
# MAX_GRAD_NORM = 0.5
# CLIP_PARAM = 0.2
# VALUE_DIST_COEF = 1.0
# POLICY_DIST_COEF = 1.0

# BUFFER_SIZE = 32
# N_PI = 32                       # policy rollouts between auxiliary phases
# AUX_FREQ = N_PI
# AUX_EPOCHS = 6
# AUX_NUM_MINI_BATCH = 16

# NORMALIZE_REWARD = True
# REWARD_NORM_CLIP = 10.0
# PRETRAINED_PATH = Path("pretrained.pt")
# START = "1-1"
# ONE_STAGE = False
# EVAL_EVERY = 50_000
# SNAPSHOT_EVERY = 100_000
# OUT_DIR = Path("submission_separate_dcpg_5M")
# OBS_SHAPE = (4, 64, 84)


# class RewardNormalizer:
#     """Normalize rewards by the running standard deviation of discounted returns."""
#     def __init__(self, num_envs, gamma, clip=10.0):
#         self.ret = np.zeros(num_envs, dtype=np.float64)
#         self.gamma = gamma
#         self.clip = clip
#         self.mean = 0.0
#         self.var = 1.0
#         self.count = 1e-4

#     def __call__(self, rewards, episode_done):
#         self.ret = self.ret * self.gamma + rewards
#         batch_mean = self.ret.mean()
#         batch_var = self.ret.var()
#         batch_count = len(self.ret)
#         delta = batch_mean - self.mean
#         total = self.count + batch_count
#         self.mean += delta * batch_count / total
#         self.var = (
#             self.var * self.count
#             + batch_var * batch_count
#             + delta * delta * self.count * batch_count / total
#         ) / total
#         self.count = total
#         self.ret[episode_done] = 0.0
#         return np.clip(rewards / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


# def load_pretrained_actions(path):
#     if not path.is_file():
#         repo_checkpoint = Path(__file__).resolve().parent.parent / path.name
#         if repo_checkpoint.is_file():
#             path = repo_checkpoint
#         else:
#             raise FileNotFoundError(
#                 f"Could not find {PRETRAINED_PATH} in the working directory or repository root."
#             )
#     checkpoint = torch.load(path, map_location="cpu", weights_only=True)
#     if "online_state_dict" not in checkpoint or "actions" not in checkpoint:
#         raise ValueError("pretrained.pt is not the expected DDQN checkpoint.")
#     actions = validate_actions(checkpoint["actions"])
#     if int(checkpoint["action_dim"]) != len(actions):
#         raise ValueError("Checkpoint action_dim does not match its saved action list.")
#     if len(actions) != 7:
#         raise ValueError(f"Expected the pretrained Mario checkpoint's 7 actions; found {len(actions)}.")
#     return checkpoint, actions


# def initialize_from_ddqn(actor_critic, separate_value_network, checkpoint):
#     state = checkpoint["online_state_dict"]
#     actor_critic.encoder.load_ddqn_pretrained(state)
#     separate_value_network.encoder.load_ddqn_pretrained(state)
#     print("Initialized both Separate DCPG encoders from pretrained DDQN CNN + first FC layer.", flush=True)
#     print("Actor, critic, and separate-value output heads retain fresh initialization.", flush=True)


# def optimizer_summary(metrics):
#     stats = metrics["optimizer_stats"]
#     attempted = sum(x["attempted"] for x in stats.values())
#     applied = sum(x["applied"] for x in stats.values())
#     skipped = sum(
#         x[k] for x in stats.values()
#         for k in ("skipped_loss", "skipped_grad", "skipped_no_grad", "skipped_norm")
#     )
#     return applied, attempted, skipped


# def write_scores(path, records):
#     fields = ["environment_steps", "game_score", "stages_cleared", "last_stage", "max_x", "game_steps"]
#     with open(path, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=fields)
#         writer.writeheader()
#         writer.writerows(records)


# def append_log(path, message):
#     with open(path, "a") as f:
#         f.write(message.rstrip() + "\\n")


# def train(seed):
#     seed_everything(seed)
#     device = torch.device(DEVICE)
#     out_dir = OUT_DIR / f"seed_{seed}"
#     out_dir.mkdir(parents=True, exist_ok=True)
#     seed_log = out_dir / "training_log.txt"
#     run_log = OUT_DIR / "training_log.txt"

#     start_message = (
#         f"Starting seed {seed} | target_steps={TOTAL_ENV_STEPS:,} | "
#         f"num_envs={NUM_ENVS} | rollout_steps={ROLLOUT_STEPS}"
#     )
#     with open(seed_log, "w") as f:
#         f.write(start_message + "\\n")
#     append_log(run_log, start_message)
#     print(start_message, flush=True)

#     checkpoint, actions = load_pretrained_actions(PRETRAINED_PATH)
#     num_actions = len(actions)

#     # Independent Mario instances. Synchronous stepping keeps the implementation simple
#     # and avoids subprocess/CUDA interactions on the cluster.
#     envs = [
#         make_env(start=START, one_stage=ONE_STAGE, actions=actions, shaped=True)
#         for _ in range(NUM_ENVS)
#     ]

#     try:
#         reset_results = [env.reset() for env in envs]
#         obs = np.stack([np.asarray(x[0]) for x in reset_results])
#         prev_actions = np.zeros(NUM_ENVS, dtype=np.int64)

#         actor_critic = PPOModel(OBS_SHAPE, num_actions, shared=True).to(device)
#         separate_value_network = SeparateValueNetwork(OBS_SHAPE, num_actions).to(device)
#         initialize_from_ddqn(actor_critic, separate_value_network, checkpoint)

#         agent = SeparateDCPG(
#             actor_critic=actor_critic,
#             separate_value_network=separate_value_network,
#             clip_param=CLIP_PARAM,
#             ppo_epoch=PPO_EPOCHS,
#             num_mini_batch=PPO_NUM_MINI_BATCH,
#             entropy_coef=ENTROPY_COEF,
#             lr=LR,
#             eps=ADAM_EPS,
#             max_grad_norm=MAX_GRAD_NORM,
#             buffer_size=BUFFER_SIZE,
#             aux_epoch=AUX_EPOCHS,
#             aux_freq=AUX_FREQ,
#             aux_num_mini_batch=AUX_NUM_MINI_BATCH,
#             policy_dist_coef=POLICY_DIST_COEF,
#             value_dist_coef=VALUE_DIST_COEF,
#             device=device,
#         )

#         rollouts = SeparateRolloutStorage(ROLLOUT_STEPS, NUM_ENVS, OBS_SHAPE, device)
#         rollouts.obs[0].copy_(torch.as_tensor(obs, dtype=torch.uint8, device=device))
#         rollouts.prev_actions[0, :, 0].copy_(torch.as_tensor(prev_actions, device=device))

#         reward_normalizer = RewardNormalizer(NUM_ENVS, GAMMA, REWARD_NORM_CLIP) if NORMALIZE_REWARD else None
#         episode_returns = np.zeros(NUM_ENVS, dtype=np.float64)
#         episode_count = 0
#         evaluation_records = []
#         score_steps, scores = [], []
#         best_score = float("-inf")
#         next_eval = EVAL_EVERY
#         next_snapshot = SNAPSHOT_EVERY
#         total_updates = math.ceil(TOTAL_ENV_STEPS / (NUM_ENVS * ROLLOUT_STEPS))
#         start_time = time.time()

#         print(
#             f"Seed {seed}: {NUM_ENVS} envs, rollout={ROLLOUT_STEPS}, "
#             f"batch={NUM_ENVS * ROLLOUT_STEPS}, minibatch={MINI_BATCH_SIZE}, "
#             f"PPO minibatches={PPO_NUM_MINI_BATCH}, LR={LR}, reward_norm={NORMALIZE_REWARD}",
#             flush=True,
#         )

#         for update in range(1, total_updates + 1):
#             for t in range(ROLLOUT_STEPS):
#                 state = rollouts.obs[t]
#                 previous_action = rollouts.prev_actions[t]
#                 with torch.no_grad():
#                     action_tensor, log_probs, values_theta = actor_critic.act(state, previous_action)
#                     values_phi = separate_value_network.forward_critic(state, previous_action)["value"]

#                 action_np = action_tensor.squeeze(-1).cpu().numpy().astype(np.int64)
#                 next_obs_list = []
#                 raw_rewards = np.zeros(NUM_ENVS, dtype=np.float32)
#                 episode_done = np.zeros(NUM_ENVS, dtype=bool)
#                 value_done = np.zeros(NUM_ENVS, dtype=bool)
#                 next_prev = action_np.copy()

#                 for i, env in enumerate(envs):
#                     life_before = current_life(env)
#                     next_ob, reward, terminated, truncated, info = env.step(int(action_np[i]))
#                     life_after = current_life(env)
#                     done = bool(terminated or truncated)
#                     life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
#                     raw_rewards[i] = float(reward)
#                     episode_returns[i] += float(reward)
#                     episode_done[i] = done
#                     value_done[i] = done or life_lost

#                     if done:
#                         episode_count += 1
#                         print(
#                             f"Episode {episode_count} | seed={seed} | env={i} | "
#                             f"raw_return={episode_returns[i]:.1f} | score={int(info.get('score', 0))}",
#                             flush=True,
#                         )
#                         episode_returns[i] = 0.0
#                         next_ob, _ = env.reset()
#                         next_prev[i] = 0
#                     next_obs_list.append(np.asarray(next_ob))

#                 next_obs = np.stack(next_obs_list)
#                 train_rewards = reward_normalizer(raw_rewards, episode_done) if reward_normalizer else raw_rewards
#                 masks = torch.as_tensor((~value_done).astype(np.float32).reshape(NUM_ENVS, 1), device=device)

#                 rollouts.insert(
#                     obs=torch.as_tensor(next_obs, dtype=torch.uint8, device=device),
#                     actions=action_tensor,
#                     action_log_probs=log_probs,
#                     rewards=torch.as_tensor(train_rewards.reshape(NUM_ENVS, 1), dtype=torch.float32, device=device),
#                     value_preds_theta=values_theta,
#                     value_preds_phi=values_phi,
#                     masks=masks,
#                 )
#                 rollouts.prev_actions[t + 1, :, 0].copy_(torch.as_tensor(next_prev, device=device))
#                 obs, prev_actions = next_obs, next_prev

#             with torch.no_grad():
#                 next_state = rollouts.obs[-1]
#                 next_prev_tensor = rollouts.prev_actions[-1]
#                 next_value_theta = actor_critic.forward_critic(next_state, next_prev_tensor)["value"]
#                 next_value_phi = separate_value_network.forward_critic(next_state, next_prev_tensor)["value"]

#             rollouts.compute_returns(next_value_theta, next_value_phi, GAMMA, GAE_LAMBDA)
#             rollouts.compute_advantages()

#             for name, targets in (("theta", rollouts.returns_theta), ("phi", rollouts.returns_phi)):
#                 if not torch.isfinite(targets).all():
#                     raise FloatingPointError(f"Non-finite {name} return targets at update {update}")

#             metrics = agent.update(rollouts)
#             rollouts.after_update()
#             env_steps = min(update * NUM_ENVS * ROLLOUT_STEPS, TOTAL_ENV_STEPS)

#             if update % 10 == 0:
#                 applied, attempted, skipped = optimizer_summary(metrics)
#                 elapsed = max(time.time() - start_time, 1e-6)
#                 print(
#                     f"Update {update}/{total_updates} | env_steps={env_steps} | "
#                     f"policy_loss={metrics['action_loss']:.5f} | entropy={metrics['dist_entropy']:.4f} | "
#                     f"separate_value_loss={metrics['separate_value_loss']:.3f} | "
#                     f"aux_value_loss={metrics['value_loss']:.3f} | KL={metrics['policy_dist']:.6f} | "
#                     f"optimizer={applied}/{attempted} | skipped={skipped} | "
#                     f"steps_per_sec={env_steps / elapsed:.1f}",
#                     flush=True,
#                 )

#             if env_steps >= next_eval:
#                 policy = SeparateDCPGPolicy(actor_critic, actions)
#                 result = play_game(policy, actions)
#                 actor_critic.train()
#                 record = {
#                     "environment_steps": env_steps,
#                     "game_score": result["game_score"],
#                     "stages_cleared": result["stages_cleared"],
#                     "last_stage": result["last_stage"],
#                     "max_x": result["max_x"],
#                     "game_steps": result["steps"],
#                 }
#                 evaluation_records.append(record)
#                 score_steps.append(env_steps)
#                 scores.append(result["game_score"])
#                 write_scores(out_dir / "scores.csv", evaluation_records)
#                 evaluation_message = (
#                     f"Seed {seed} | environment_steps={env_steps:,} | "
#                     f"game_score={result['game_score']} | "
#                     f"stages_cleared={result['stages_cleared']} | "
#                     f"last_stage={result['last_stage']} | "
#                     f"max_x={result['max_x']} | game_steps={result['steps']}"
#                 )
#                 print(f"\\n{evaluation_message}\\n", flush=True)
#                 append_log(seed_log, evaluation_message)
#                 append_log(run_log, evaluation_message)
#                 if result["game_score"] > best_score:
#                     best_score = result["game_score"]
#                     save_separate_policy(actor_critic, separate_value_network, out_dir / "best.pt", actions)
#                 plt.figure(figsize=(9, 5))
#                 plt.plot(score_steps, scores, marker="o", label="Game score")
#                 plt.xlabel("Environment steps")
#                 plt.ylabel("Game score")
#                 plt.title(f"Separate DCPG - seed {seed}")
#                 plt.grid(True)
#                 plt.legend()
#                 plt.tight_layout()
#                 plt.savefig(out_dir / "score_vs_environment_steps.png")
#                 plt.close()
#                 next_eval += EVAL_EVERY

#             if env_steps >= next_snapshot:
#                 save_separate_policy(actor_critic, separate_value_network,
#                                      out_dir / f"step_{env_steps:07d}.pt", actions)
#                 next_snapshot += SNAPSHOT_EVERY

#         save_separate_policy(actor_critic, separate_value_network, out_dir / "final.pt", actions)
#         print(f"Saved {(out_dir / 'final.pt').resolve()}", flush=True)
#         return score_steps, scores, evaluation_records
#     finally:
#         for env in envs:
#             env.close()


# def plot_all_seeds(results):
#     if not results:
#         return

#     output_dir = OUT_DIR
#     output_dir.mkdir(parents=True, exist_ok=True)

#     steps = results[0][0]
#     if any(result[0] != steps for result in results[1:]):
#         raise ValueError("Evaluation steps differ between seeds; cannot calculate a pointwise average.")

#     all_scores = np.asarray([result[1] for result in results], dtype=np.float64)
#     mean_scores = all_scores.mean(axis=0)
#     std_scores = all_scores.std(axis=0)

#     all_stages = np.asarray(
#         [[record["stages_cleared"] for record in result[2]] for result in results],
#         dtype=np.float64,
#     )
#     mean_stages = all_stages.mean(axis=0)
#     std_stages = all_stages.std(axis=0)

#     combined_csv = output_dir / "combined_scores.csv"
#     with open(combined_csv, "w", newline="") as f:
#         writer = csv.writer(f)
#         header = (
#             ["environment_steps"]
#             + [f"seed_{seed}_game_score" for seed in SEEDS]
#             + ["mean_game_score", "std_game_score"]
#             + [f"seed_{seed}_stages_cleared" for seed in SEEDS]
#             + ["mean_stages_cleared", "std_stages_cleared"]
#         )
#         writer.writerow(header)

#         for i, step in enumerate(steps):
#             writer.writerow(
#                 [step]
#                 + list(all_scores[:, i])
#                 + [mean_scores[i], std_scores[i]]
#                 + list(all_stages[:, i])
#                 + [mean_stages[i], std_stages[i]]
#             )

#     plt.figure(figsize=(11, 6))
#     for i, seed in enumerate(SEEDS):
#         plt.plot(
#             steps, all_scores[i], marker="o", alpha=0.45,
#             linewidth=1, label=f"Seed {seed}"
#         )
#     plt.plot(
#         steps, mean_scores, marker="o", linewidth=2.5,
#         label="Mean game score (3 seeds)"
#     )
#     plt.fill_between(
#         steps, mean_scores - std_scores, mean_scores + std_scores,
#         alpha=0.2, label="Standard deviation"
#     )
#     plt.xlabel("Environment steps")
#     plt.ylabel("Game score")
#     plt.title("Separate DCPG - 5M Steps: Average Across 3 Seeds")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig(output_dir / "average_learning_curve.png")
#     plt.close()

#     plt.figure(figsize=(11, 6))
#     plt.plot(
#         steps, mean_stages, marker="o", linewidth=2.5,
#         label="Mean stages cleared"
#     )
#     plt.fill_between(
#         steps, mean_stages - std_stages, mean_stages + std_stages,
#         alpha=0.2, label="Standard deviation"
#     )
#     plt.xlabel("Environment steps")
#     plt.ylabel("Stages cleared")
#     plt.title("Separate DCPG - 5M Steps: Average Stages Cleared")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig(output_dir / "average_stages_cleared.png")
#     plt.close()

#     print(f"Saved combined CSV: {combined_csv.resolve()}", flush=True)
#     print(
#         f"Saved average graph: {(output_dir / 'average_learning_curve.png').resolve()}",
#         flush=True,
#     )


# if __name__ == "__main__":
#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     master_log = OUT_DIR / "training_log.txt"

#     with open(master_log, "w") as f:
#         f.write("Separate DCPG 5M-step experiment\\n")
#         f.write(f"Seeds: {SEEDS}\\n")
#         f.write(f"Environment steps per seed: {TOTAL_ENV_STEPS:,}\\n")
#         f.write(f"Parallel environments: {NUM_ENVS}\\n")
#         f.write(f"Rollout steps per environment: {ROLLOUT_STEPS}\\n")
#         f.write(f"Gamma: {GAMMA} | GAE lambda: {GAE_LAMBDA}\\n")
#         f.write(f"PPO epochs: {PPO_EPOCHS} | minibatch size: {MINI_BATCH_SIZE}\\n")
#         f.write(f"Learning rate: {LR} | auxiliary epochs: {AUX_EPOCHS}\\n")
#         f.write(f"Evaluation interval: {EVAL_EVERY:,}\\n")
#         f.write("\\nEvaluation results\\n")

#     results = []
#     for seed in SEEDS:
#         print(f"\\nStarting Separate DCPG 5M | seed={seed}\\n", flush=True)
#         results.append(train(seed))

#     plot_all_seeds(results)
#     append_log(master_log, "All seed training runs completed.")
#     print("\\nAll Separate DCPG 5M training runs completed.", flush=True)

# from pathlib import Path
# import csv
# import math
# import time
# from concurrent.futures import ThreadPoolExecutor

# import matplotlib.pyplot as plt
# import numpy as np
# import torch

# from algorithms.models import PPOModel, SeparateValueNetwork
# from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG
# from algorithms.separate_storages import SeparateRolloutStorage
# from agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
# from ddqn import DDQNAgent
# from mario.mario_env import DEVICE, make_env, play_game, current_life, seed_everything, validate_actions


# # ---------------------------------------------------------------------
# # Experiment configuration
# # ---------------------------------------------------------------------
# SEEDS = [2, 3, 4]
# TOTAL_ENV_STEPS = 5_000_000       # aggregate steps across all parallel environments
# NUM_ENVS = 8
# ROLLOUT_STEPS = 256               # per environment
# GAMMA = 0.999
# GAE_LAMBDA = 0.95

# PPO_EPOCHS = 3
# MINI_BATCH_SIZE = 256
# # 8 envs * 256 steps = 2048 samples; 2048 / 256 = 8 minibatches.
# PPO_NUM_MINI_BATCH = (NUM_ENVS * ROLLOUT_STEPS) // MINI_BATCH_SIZE

# LR = 5e-4
# ADAM_EPS = 1e-5
# ENTROPY_COEF = 0.05
# MAX_GRAD_NORM = 0.5
# CLIP_PARAM = 0.2
# VALUE_DIST_COEF = 1.0
# POLICY_DIST_COEF = 1.0

# BUFFER_SIZE = 32
# N_PI = 32                       # policy rollouts between auxiliary phases
# AUX_FREQ = N_PI
# AUX_EPOCHS = 6
# AUX_NUM_MINI_BATCH = 16

# NORMALIZE_REWARD = True
# REWARD_NORM_CLIP = 10.0
# PRETRAINED_PATH = Path("pretrained.pt")
# START = "1-1"
# ONE_STAGE = False
# EVAL_EVERY = 50_000
# SNAPSHOT_EVERY = 100_000
# OUT_DIR = Path("submission_separate_dcpg_5M")
# OBS_SHAPE = (4, 64, 84)


# class RewardNormalizer:
#     """Normalize rewards by the running standard deviation of discounted returns."""
#     def __init__(self, num_envs, gamma, clip=10.0):
#         self.ret = np.zeros(num_envs, dtype=np.float64)
#         self.gamma = gamma
#         self.clip = clip
#         self.mean = 0.0
#         self.var = 1.0
#         self.count = 1e-4

#     def __call__(self, rewards, episode_done):
#         self.ret = self.ret * self.gamma + rewards
#         batch_mean = self.ret.mean()
#         batch_var = self.ret.var()
#         batch_count = len(self.ret)
#         delta = batch_mean - self.mean
#         total = self.count + batch_count
#         self.mean += delta * batch_count / total
#         self.var = (
#             self.var * self.count
#             + batch_var * batch_count
#             + delta * delta * self.count * batch_count / total
#         ) / total
#         self.count = total
#         self.ret[episode_done] = 0.0
#         return np.clip(rewards / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


# def load_pretrained_actions(path):
#     if not path.is_file():
#         repo_checkpoint = Path(__file__).resolve().parent.parent / path.name
#         if repo_checkpoint.is_file():
#             path = repo_checkpoint
#         else:
#             raise FileNotFoundError(
#                 f"Could not find {PRETRAINED_PATH} in the working directory or repository root."
#             )
#     checkpoint = torch.load(path, map_location="cpu", weights_only=True)
#     if "online_state_dict" not in checkpoint or "actions" not in checkpoint:
#         raise ValueError("pretrained.pt is not the expected DDQN checkpoint.")
#     actions = validate_actions(checkpoint["actions"])
#     if int(checkpoint["action_dim"]) != len(actions):
#         raise ValueError("Checkpoint action_dim does not match its saved action list.")
#     if len(actions) != 7:
#         raise ValueError(f"Expected the pretrained Mario checkpoint's 7 actions; found {len(actions)}.")
#     return checkpoint, actions


# def initialize_from_ddqn(actor_critic, separate_value_network, checkpoint):
#     state = checkpoint["online_state_dict"]
#     actor_critic.encoder.load_ddqn_pretrained(state)
#     separate_value_network.encoder.load_ddqn_pretrained(state)
#     print("Initialized both Separate DCPG encoders from pretrained DDQN CNN + first FC layer.", flush=True)
#     print("Actor, critic, and separate-value output heads retain fresh initialization.", flush=True)


# def optimizer_summary(metrics):
#     stats = metrics["optimizer_stats"]
#     attempted = sum(x["attempted"] for x in stats.values())
#     applied = sum(x["applied"] for x in stats.values())
#     skipped = sum(
#         x[k] for x in stats.values()
#         for k in ("skipped_loss", "skipped_grad", "skipped_no_grad", "skipped_norm")
#     )
#     return applied, attempted, skipped


# def write_scores(path, records):
#     fields = ["environment_steps", "game_score", "stages_cleared", "last_stage", "max_x", "game_steps"]
#     with open(path, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=fields)
#         writer.writeheader()
#         writer.writerows(records)


# def append_log(path, message):
#     with open(path, "a") as f:
#         f.write(message.rstrip() + "\\n")


# def step_mario_env(env, action):
#     """Advance one independent Mario environment by one action."""
#     life_before = current_life(env)
#     next_ob, reward, terminated, truncated, info = env.step(int(action))
#     life_after = current_life(env)
#     return next_ob, reward, terminated, truncated, info, life_before, life_after


# def train(seed):
#     seed_everything(seed)
#     device = torch.device(DEVICE)
#     out_dir = OUT_DIR / f"seed_{seed}"
#     out_dir.mkdir(parents=True, exist_ok=True)
#     seed_log = out_dir / "training_log.txt"
#     run_log = OUT_DIR / "training_log.txt"

#     start_message = (
#         f"Starting seed {seed} | target_steps={TOTAL_ENV_STEPS:,} | "
#         f"num_envs={NUM_ENVS} | rollout_steps={ROLLOUT_STEPS}"
#     )
#     with open(seed_log, "w") as f:
#         f.write(start_message + "\\n")
#     append_log(run_log, start_message)
#     print(start_message, flush=True)

#     checkpoint, actions = load_pretrained_actions(PRETRAINED_PATH)
#     num_actions = len(actions)

#     # Independent Mario instances. Synchronous stepping keeps the implementation simple
#     # and avoids subprocess/CUDA interactions on the cluster.
#     envs = [
#         make_env(start=START, one_stage=ONE_STAGE, actions=actions, shaped=True)
#         for _ in range(NUM_ENVS)
#     ]
#     env_workers = ThreadPoolExecutor(max_workers=NUM_ENVS)

#     try:
#         reset_results = [env.reset() for env in envs]
#         obs = np.stack([np.asarray(x[0]) for x in reset_results])
#         prev_actions = np.zeros(NUM_ENVS, dtype=np.int64)

#         actor_critic = PPOModel(OBS_SHAPE, num_actions, shared=True).to(device)
#         separate_value_network = SeparateValueNetwork(OBS_SHAPE, num_actions).to(device)
#         initialize_from_ddqn(actor_critic, separate_value_network, checkpoint)

#         agent = SeparateDCPG(
#             actor_critic=actor_critic,
#             separate_value_network=separate_value_network,
#             clip_param=CLIP_PARAM,
#             ppo_epoch=PPO_EPOCHS,
#             num_mini_batch=PPO_NUM_MINI_BATCH,
#             entropy_coef=ENTROPY_COEF,
#             lr=LR,
#             eps=ADAM_EPS,
#             max_grad_norm=MAX_GRAD_NORM,
#             buffer_size=BUFFER_SIZE,
#             aux_epoch=AUX_EPOCHS,
#             aux_freq=AUX_FREQ,
#             aux_num_mini_batch=AUX_NUM_MINI_BATCH,
#             policy_dist_coef=POLICY_DIST_COEF,
#             value_dist_coef=VALUE_DIST_COEF,
#             device=device,
#         )

#         rollouts = SeparateRolloutStorage(ROLLOUT_STEPS, NUM_ENVS, OBS_SHAPE, device)
#         rollouts.obs[0].copy_(torch.as_tensor(obs, dtype=torch.uint8, device=device))
#         rollouts.prev_actions[0, :, 0].copy_(torch.as_tensor(prev_actions, device=device))

#         reward_normalizer = RewardNormalizer(NUM_ENVS, GAMMA, REWARD_NORM_CLIP) if NORMALIZE_REWARD else None
#         episode_returns = np.zeros(NUM_ENVS, dtype=np.float64)
#         episode_count = 0
#         evaluation_records = []
#         score_steps, scores = [], []
#         best_score = float("-inf")
#         next_eval = EVAL_EVERY
#         next_snapshot = SNAPSHOT_EVERY
#         total_updates = math.ceil(TOTAL_ENV_STEPS / (NUM_ENVS * ROLLOUT_STEPS))
#         start_time = time.time()

#         print(
#             f"Seed {seed}: {NUM_ENVS} envs, rollout={ROLLOUT_STEPS}, "
#             f"batch={NUM_ENVS * ROLLOUT_STEPS}, minibatch={MINI_BATCH_SIZE}, "
#             f"PPO minibatches={PPO_NUM_MINI_BATCH}, LR={LR}, reward_norm={NORMALIZE_REWARD}",
#             flush=True,
#         )

#         for update in range(1, total_updates + 1):
#             for t in range(ROLLOUT_STEPS):
#                 state = rollouts.obs[t]
#                 previous_action = rollouts.prev_actions[t]
#                 with torch.no_grad():
#                     action_tensor, log_probs, values_theta = actor_critic.act(state, previous_action)
#                     values_phi = separate_value_network.forward_critic(state, previous_action)["value"]

#                 action_np = action_tensor.squeeze(-1).cpu().numpy().astype(np.int64)
#                 next_obs_list = []
#                 raw_rewards = np.zeros(NUM_ENVS, dtype=np.float32)
#                 episode_done = np.zeros(NUM_ENVS, dtype=bool)
#                 value_done = np.zeros(NUM_ENVS, dtype=bool)
#                 next_prev = action_np.copy()

#                 step_results = env_workers.map(step_mario_env, envs, action_np)

#                 for i, (env, result) in enumerate(zip(envs, step_results)):
#                     (
#                         next_ob,
#                         reward,
#                         terminated,
#                         truncated,
#                         info,
#                         life_before,
#                         life_after,
#                     ) = result

#                     done = bool(terminated or truncated)
#                     life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
#                     raw_rewards[i] = float(reward)
#                     episode_returns[i] += float(reward)
#                     episode_done[i] = done
#                     value_done[i] = done or life_lost

#                     if done:
#                         episode_count += 1
#                         print(
#                             f"Episode {episode_count} | seed={seed} | env={i} | "
#                             f"raw_return={episode_returns[i]:.1f} | score={int(info.get('score', 0))}",
#                             flush=True,
#                         )
#                         episode_returns[i] = 0.0
#                         next_ob, _ = env.reset()
#                         next_prev[i] = 0
#                     next_obs_list.append(np.asarray(next_ob))

#                 next_obs = np.stack(next_obs_list)
#                 train_rewards = reward_normalizer(raw_rewards, episode_done) if reward_normalizer else raw_rewards
#                 masks = torch.as_tensor((~value_done).astype(np.float32).reshape(NUM_ENVS, 1), device=device)

#                 rollouts.insert(
#                     obs=torch.as_tensor(next_obs, dtype=torch.uint8, device=device),
#                     actions=action_tensor,
#                     action_log_probs=log_probs,
#                     rewards=torch.as_tensor(train_rewards.reshape(NUM_ENVS, 1), dtype=torch.float32, device=device),
#                     value_preds_theta=values_theta,
#                     value_preds_phi=values_phi,
#                     masks=masks,
#                 )
#                 rollouts.prev_actions[t + 1, :, 0].copy_(torch.as_tensor(next_prev, device=device))
#                 obs, prev_actions = next_obs, next_prev

#             with torch.no_grad():
#                 next_state = rollouts.obs[-1]
#                 next_prev_tensor = rollouts.prev_actions[-1]
#                 next_value_theta = actor_critic.forward_critic(next_state, next_prev_tensor)["value"]
#                 next_value_phi = separate_value_network.forward_critic(next_state, next_prev_tensor)["value"]

#             rollouts.compute_returns(next_value_theta, next_value_phi, GAMMA, GAE_LAMBDA)
#             rollouts.compute_advantages()

#             for name, targets in (("theta", rollouts.returns_theta), ("phi", rollouts.returns_phi)):
#                 if not torch.isfinite(targets).all():
#                     raise FloatingPointError(f"Non-finite {name} return targets at update {update}")

#             metrics = agent.update(rollouts)
#             rollouts.after_update()
#             env_steps = min(update * NUM_ENVS * ROLLOUT_STEPS, TOTAL_ENV_STEPS)

#             if update % 10 == 0:
#                 applied, attempted, skipped = optimizer_summary(metrics)
#                 elapsed = max(time.time() - start_time, 1e-6)
#                 print(
#                     f"Update {update}/{total_updates} | env_steps={env_steps} | "
#                     f"policy_loss={metrics['action_loss']:.5f} | entropy={metrics['dist_entropy']:.4f} | "
#                     f"separate_value_loss={metrics['separate_value_loss']:.3f} | "
#                     f"aux_value_loss={metrics['value_loss']:.3f} | KL={metrics['policy_dist']:.6f} | "
#                     f"optimizer={applied}/{attempted} | skipped={skipped} | "
#                     f"steps_per_sec={env_steps / elapsed:.1f}",
#                     flush=True,
#                 )

#             if env_steps >= next_eval:
#                 policy = SeparateDCPGPolicy(actor_critic, actions)
#                 result = play_game(policy, actions)
#                 actor_critic.train()
#                 record = {
#                     "environment_steps": env_steps,
#                     "game_score": result["game_score"],
#                     "stages_cleared": result["stages_cleared"],
#                     "last_stage": result["last_stage"],
#                     "max_x": result["max_x"],
#                     "game_steps": result["steps"],
#                 }
#                 evaluation_records.append(record)
#                 score_steps.append(env_steps)
#                 scores.append(result["game_score"])
#                 write_scores(out_dir / "scores.csv", evaluation_records)
#                 evaluation_message = (
#                     f"Seed {seed} | environment_steps={env_steps:,} | "
#                     f"game_score={result['game_score']} | "
#                     f"stages_cleared={result['stages_cleared']} | "
#                     f"last_stage={result['last_stage']} | "
#                     f"max_x={result['max_x']} | game_steps={result['steps']}"
#                 )
#                 print(f"\\n{evaluation_message}\\n", flush=True)
#                 append_log(seed_log, evaluation_message)
#                 append_log(run_log, evaluation_message)
#                 if result["game_score"] > best_score:
#                     best_score = result["game_score"]
#                     save_separate_policy(actor_critic, separate_value_network, out_dir / "best.pt", actions)
#                 plt.figure(figsize=(9, 5))
#                 plt.plot(score_steps, scores, marker="o", label="Game score")
#                 plt.xlabel("Environment steps")
#                 plt.ylabel("Game score")
#                 plt.title(f"Separate DCPG - seed {seed}")
#                 plt.grid(True)
#                 plt.legend()
#                 plt.tight_layout()
#                 plt.savefig(out_dir / "score_vs_environment_steps.png")
#                 plt.close()
#                 next_eval += EVAL_EVERY

#             if env_steps >= next_snapshot:
#                 save_separate_policy(actor_critic, separate_value_network,
#                                     out_dir / f"step_{env_steps:07d}.pt", actions)
#                 next_snapshot += SNAPSHOT_EVERY

#         save_separate_policy(actor_critic, separate_value_network, out_dir / "final.pt", actions)
#         print(f"Saved {(out_dir / 'final.pt').resolve()}", flush=True)
#         return score_steps, scores, evaluation_records
#     finally:
#         env_workers.shutdown(wait=True)
#         for env in envs:
#             env.close()


# def plot_all_seeds(results):
#     if not results:
#         return

#     output_dir = OUT_DIR
#     output_dir.mkdir(parents=True, exist_ok=True)

#     steps = results[0][0]
#     if any(result[0] != steps for result in results[1:]):
#         raise ValueError("Evaluation steps differ between seeds; cannot calculate a pointwise average.")

#     all_scores = np.asarray([result[1] for result in results], dtype=np.float64)
#     mean_scores = all_scores.mean(axis=0)
#     std_scores = all_scores.std(axis=0)

#     all_stages = np.asarray(
#         [[record["stages_cleared"] for record in result[2]] for result in results],
#         dtype=np.float64,
#     )
#     mean_stages = all_stages.mean(axis=0)
#     std_stages = all_stages.std(axis=0)

#     combined_csv = output_dir / "combined_scores.csv"
#     with open(combined_csv, "w", newline="") as f:
#         writer = csv.writer(f)
#         header = (
#             ["environment_steps"]
#             + [f"seed_{seed}_game_score" for seed in SEEDS]
#             + ["mean_game_score", "std_game_score"]
#             + [f"seed_{seed}_stages_cleared" for seed in SEEDS]
#             + ["mean_stages_cleared", "std_stages_cleared"]
#         )
#         writer.writerow(header)

#         for i, step in enumerate(steps):
#             writer.writerow(
#                 [step]
#                 + list(all_scores[:, i])
#                 + [mean_scores[i], std_scores[i]]
#                 + list(all_stages[:, i])
#                 + [mean_stages[i], std_stages[i]]
#             )

#     plt.figure(figsize=(11, 6))
#     for i, seed in enumerate(SEEDS):
#         plt.plot(
#             steps, all_scores[i], marker="o", alpha=0.45,
#             linewidth=1, label=f"Seed {seed}"
#         )
#     plt.plot(
#         steps, mean_scores, marker="o", linewidth=2.5,
#         label="Mean game score (3 seeds)"
#     )
#     plt.fill_between(
#         steps, mean_scores - std_scores, mean_scores + std_scores,
#         alpha=0.2, label="Standard deviation"
#     )
#     plt.xlabel("Environment steps")
#     plt.ylabel("Game score")
#     plt.title("Separate DCPG - 5M Steps: Average Across 3 Seeds")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig(output_dir / "average_learning_curve.png")
#     plt.close()

#     plt.figure(figsize=(11, 6))
#     plt.plot(
#         steps, mean_stages, marker="o", linewidth=2.5,
#         label="Mean stages cleared"
#     )
#     plt.fill_between(
#         steps, mean_stages - std_stages, mean_stages + std_stages,
#         alpha=0.2, label="Standard deviation"
#     )
#     plt.xlabel("Environment steps")
#     plt.ylabel("Stages cleared")
#     plt.title("Separate DCPG - 5M Steps: Average Stages Cleared")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig(output_dir / "average_stages_cleared.png")
#     plt.close()

#     print(f"Saved combined CSV: {combined_csv.resolve()}", flush=True)
#     print(
#         f"Saved average graph: {(output_dir / 'average_learning_curve.png').resolve()}",
#         flush=True,
#     )


# if __name__ == "__main__":
#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     master_log = OUT_DIR / "training_log.txt"

#     with open(master_log, "w") as f:
#         f.write("Separate DCPG 5M-step experiment\\n")
#         f.write(f"Seeds: {SEEDS}\\n")
#         f.write(f"Environment steps per seed: {TOTAL_ENV_STEPS:,}\\n")
#         f.write(f"Parallel environments: {NUM_ENVS}\\n")
#         f.write(f"Rollout steps per environment: {ROLLOUT_STEPS}\\n")
#         f.write(f"Gamma: {GAMMA} | GAE lambda: {GAE_LAMBDA}\\n")
#         f.write(f"PPO epochs: {PPO_EPOCHS} | minibatch size: {MINI_BATCH_SIZE}\\n")
#         f.write(f"Learning rate: {LR} | auxiliary epochs: {AUX_EPOCHS}\\n")
#         f.write(f"Evaluation interval: {EVAL_EVERY:,}\\n")
#         f.write("\\nEvaluation results\\n")

#     results = []
#     for seed in SEEDS:
#         print(f"\\nStarting Separate DCPG 5M | seed={seed}\\n", flush=True)
#         results.append(train(seed))

#     plot_all_seeds(results)
#     append_log(master_log, "All seed training runs completed.")
#     print("\\nAll Separate DCPG 5M training runs completed.", flush=True)


# from pathlib import Path
# from concurrent.futures import ThreadPoolExecutor
# import csv
# import math
# import shutil
# import time

# import matplotlib.pyplot as plt
# import numpy as np
# import torch

# from algorithms.models import PPOModel, SeparateValueNetwork
# from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG
# from algorithms.separate_storages import SeparateRolloutStorage
# from agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
# from mario.mario_env import (
#     DEVICE,
#     make_env,
#     play_game,
#     current_life,
#     seed_everything,
#     validate_actions,
# )


# # --------------------------------------------------
# # Experiment configuration
# # --------------------------------------------------

# SEEDS = [2, 3, 4]

# TOTAL_ENV_STEPS = 5_000_000

# NUM_ENVS = 8
# ROLLOUT_STEPS = 256

# GAMMA = 0.999
# GAE_LAMBDA = 0.95

# PPO_EPOCHS = 3
# MINI_BATCH_SIZE = 256
# PPO_NUM_MINI_BATCH = (NUM_ENVS * ROLLOUT_STEPS) // MINI_BATCH_SIZE

# LR = 5e-4
# ADAM_EPS = 1e-5
# ENTROPY_COEF = 0.05
# MAX_GRAD_NORM = 0.5
# CLIP_PARAM = 0.2

# VALUE_DIST_COEF = 1.0
# POLICY_DIST_COEF = 1.0

# BUFFER_SIZE = 32
# N_PI = 32
# AUX_FREQ = N_PI
# AUX_EPOCHS = 6
# AUX_NUM_MINI_BATCH = 16

# NORMALIZE_REWARD = True
# REWARD_NORM_CLIP = 10.0

# PRETRAINED_PATH = Path("pretrained.pt")

# START = "1-1"
# ONE_STAGE = False

# EVAL_EVERY = 50_000
# SNAPSHOT_EVERY = 100_000

# OUT_DIR = Path("submission_separate_dcpg_5M_optimized")

# OBS_SHAPE = (4, 64, 84)

# # Seed 2 warm-start checkpoint.
# RESUME_SEED = 2
# RESUME_ENV_STEPS = 1_900_544

# RESUME_CHECKPOINT = Path(
#     "submission_separate_dcpg_5M/seed_2/step_1900544.pt"
# )

# RESUME_SCORES = Path(
#     "submission_separate_dcpg_5M/seed_2/scores.csv"
# )

# RESUME_BEST = Path(
#     "submission_separate_dcpg_5M/seed_2/best.pt"
# )


# # --------------------------------------------------
# # Parallel environment execution
# # --------------------------------------------------

# def step_environment(args):
#     env, action = args

#     life_before = current_life(env)

#     next_obs, reward, terminated, truncated, info = env.step(
#         int(action)
#     )

#     life_after = current_life(env)

#     done = bool(terminated or truncated)

#     life_lost = (
#         life_after != life_before
#         and (life_after == 255 or life_after < life_before)
#     )

#     value_done = done or life_lost

#     return (
#         np.asarray(next_obs),
#         float(reward),
#         done,
#         value_done,
#         info,
#     )


# # --------------------------------------------------
# # Reward normalization
# # --------------------------------------------------

# class RewardNormalizer:

#     def __init__(self, num_envs, gamma, clip=10.0):
#         self.ret = np.zeros(num_envs, dtype=np.float64)
#         self.gamma = gamma
#         self.clip = clip
#         self.mean = 0.0
#         self.var = 1.0
#         self.count = 1e-4

#     def __call__(self, rewards, episode_done):

#         self.ret = self.ret * self.gamma + rewards

#         batch_mean = self.ret.mean()
#         batch_var = self.ret.var()
#         batch_count = len(self.ret)

#         delta = batch_mean - self.mean
#         total = self.count + batch_count

#         self.mean += delta * batch_count / total

#         self.var = (
#             self.var * self.count
#             + batch_var * batch_count
#             + delta * delta * self.count * batch_count / total
#         ) / total

#         self.count = total

#         self.ret[episode_done] = 0.0

#         return np.clip(
#             rewards / np.sqrt(self.var + 1e-8),
#             -self.clip,
#             self.clip,
#         ).astype(np.float32)


# # --------------------------------------------------
# # Checkpoint initialization
# # --------------------------------------------------

# def load_pretrained_actions(path):

#     if not path.is_file():
#         repo_checkpoint = Path(__file__).resolve().parent.parent / path.name

#         if repo_checkpoint.is_file():
#             path = repo_checkpoint
#         else:
#             raise FileNotFoundError(
#                 f"Could not find pretrained checkpoint: {path}"
#             )

#     checkpoint = torch.load(
#         path,
#         map_location="cpu",
#         weights_only=True,
#     )

#     if "online_state_dict" not in checkpoint or "actions" not in checkpoint:
#         raise ValueError("Invalid pretrained DDQN checkpoint.")

#     actions = validate_actions(checkpoint["actions"])

#     if int(checkpoint["action_dim"]) != len(actions):
#         raise ValueError("Checkpoint action dimension mismatch.")

#     if len(actions) != 7:
#         raise ValueError("Expected seven Mario actions.")

#     return checkpoint, actions


# def initialize_from_ddqn(
#     actor_critic,
#     separate_value_network,
#     checkpoint,
# ):

#     state = checkpoint["online_state_dict"]

#     actor_critic.encoder.load_ddqn_pretrained(state)

#     separate_value_network.encoder.load_ddqn_pretrained(state)

#     print(
#         "Initialized both encoders from pretrained DDQN.",
#         flush=True,
#     )


# def initialize_from_separate_checkpoint(
#     actor_critic,
#     separate_value_network,
#     checkpoint_path,
# ):

#     checkpoint = torch.load(
#         checkpoint_path,
#         map_location="cpu",
#         weights_only=True,
#     )

#     if checkpoint.get("algorithm") != "separate_dcpg":
#         raise ValueError("Checkpoint is not a Separate DCPG checkpoint.")

#     if tuple(checkpoint["obs_shape"]) != OBS_SHAPE:
#         raise ValueError("Checkpoint observation shape mismatch.")

#     if int(checkpoint["num_actions"]) != 7:
#         raise ValueError("Checkpoint action dimension mismatch.")

#     actor_critic.load_state_dict(
#         checkpoint["actor_critic_state_dict"]
#     )

#     separate_value_network.load_state_dict(
#         checkpoint["separate_value_state_dict"]
#     )

#     actions = validate_actions(checkpoint["actions"])

#     print(
#         f"Loaded Separate DCPG checkpoint: {checkpoint_path}",
#         flush=True,
#     )

#     return actions


# # --------------------------------------------------
# # Logging and plotting
# # --------------------------------------------------

# def optimizer_summary(metrics):

#     stats = metrics["optimizer_stats"]

#     attempted = sum(x["attempted"] for x in stats.values())

#     applied = sum(x["applied"] for x in stats.values())

#     skipped = sum(
#         x[k]
#         for x in stats.values()
#         for k in (
#             "skipped_loss",
#             "skipped_grad",
#             "skipped_no_grad",
#             "skipped_norm",
#         )
#     )

#     return applied, attempted, skipped


# def read_scores(path):

#     if not path.is_file():
#         return []

#     records = []

#     with open(path, newline="") as f:
#         for row in csv.DictReader(f):
#             records.append({
#                 "environment_steps": int(row["environment_steps"]),
#                 "game_score": int(row["game_score"]),
#                 "stages_cleared": int(row["stages_cleared"]),
#                 "last_stage": row["last_stage"],
#                 "max_x": int(row["max_x"]),
#                 "game_steps": int(row["game_steps"]),
#             })

#     return records


# def write_scores(path, records):

#     fields = [
#         "environment_steps",
#         "game_score",
#         "stages_cleared",
#         "last_stage",
#         "max_x",
#         "game_steps",
#     ]

#     with open(path, "w", newline="") as f:

#         writer = csv.DictWriter(f, fieldnames=fields)

#         writer.writeheader()

#         writer.writerows(records)


# def plot_seed(out_dir, seed, records):

#     if not records:
#         return

#     steps = [r["environment_steps"] for r in records]

#     scores = [r["game_score"] for r in records]

#     plt.figure(figsize=(9, 5))

#     plt.plot(
#         steps,
#         scores,
#         marker="o",
#         label=f"Seed {seed}",
#     )

#     plt.xlabel("Environment steps")
#     plt.ylabel("Game score")

#     plt.title(f"Optimized Separate DCPG - Seed {seed}")

#     plt.grid(True)
#     plt.legend()
#     plt.tight_layout()

#     plt.savefig(
#         out_dir / "score_vs_environment_steps.png"
#     )

#     plt.close()


# # --------------------------------------------------
# # Training
# # --------------------------------------------------

# def train(seed):

#     seed_everything(seed)

#     device = torch.device(DEVICE)

#     out_dir = OUT_DIR / f"seed_{seed}"

#     if out_dir.exists() and any(out_dir.iterdir()):
#         raise FileExistsError(
#             f"Output directory is not empty: {out_dir}"
#         )

#     out_dir.mkdir(parents=True, exist_ok=True)

#     # Determine whether this is a warm-start continuation.

#     resume = seed == RESUME_SEED

#     if resume:

#         if not RESUME_CHECKPOINT.is_file():
#             raise FileNotFoundError(RESUME_CHECKPOINT)

#         start_env_steps = RESUME_ENV_STEPS

#         checkpoint = torch.load(
#             RESUME_CHECKPOINT,
#             map_location="cpu",
#             weights_only=True,
#         )

#         actions = validate_actions(checkpoint["actions"])

#         evaluation_records = read_scores(RESUME_SCORES)

#         if RESUME_BEST.is_file():
#             shutil.copy2(
#                 RESUME_BEST,
#                 out_dir / "best.pt",
#             )

#         shutil.copy2(
#             RESUME_CHECKPOINT,
#             out_dir / f"step_{start_env_steps:07d}.pt",
#         )

#         print(
#             f"\nWarm-starting seed {seed} from "
#             f"{start_env_steps} environment steps.",
#             flush=True,
#         )

#     else:

#         start_env_steps = 0

#         checkpoint, actions = load_pretrained_actions(
#             PRETRAINED_PATH
#         )

#         evaluation_records = []

#     num_actions = len(actions)

#     if start_env_steps >= TOTAL_ENV_STEPS:
#         raise ValueError("Starting checkpoint already reached the target.")

#     # Create environments.

#     envs = [
#         make_env(
#             start=START,
#             one_stage=ONE_STAGE,
#             actions=actions,
#             shaped=True,
#         )
#         for _ in range(NUM_ENVS)
#     ]

#     env_workers = ThreadPoolExecutor(
#         max_workers=NUM_ENVS
#     )

#     try:

#         reset_results = [env.reset() for env in envs]

#         obs = np.stack([
#             np.asarray(x[0])
#             for x in reset_results
#         ])

#         prev_actions = np.zeros(
#             NUM_ENVS,
#             dtype=np.int64,
#         )

#         actor_critic = PPOModel(
#             OBS_SHAPE,
#             num_actions,
#             shared=True,
#         ).to(device)

#         separate_value_network = SeparateValueNetwork(
#             OBS_SHAPE,
#             num_actions,
#         ).to(device)

#         if resume:

#             initialize_from_separate_checkpoint(
#                 actor_critic,
#                 separate_value_network,
#                 RESUME_CHECKPOINT,
#             )

#         else:

#             initialize_from_ddqn(
#                 actor_critic,
#                 separate_value_network,
#                 checkpoint,
#             )

#         agent = SeparateDCPG(
#             actor_critic=actor_critic,
#             separate_value_network=separate_value_network,
#             clip_param=CLIP_PARAM,
#             ppo_epoch=PPO_EPOCHS,
#             num_mini_batch=PPO_NUM_MINI_BATCH,
#             entropy_coef=ENTROPY_COEF,
#             lr=LR,
#             eps=ADAM_EPS,
#             max_grad_norm=MAX_GRAD_NORM,
#             buffer_size=BUFFER_SIZE,
#             aux_epoch=AUX_EPOCHS,
#             aux_freq=AUX_FREQ,
#             aux_num_mini_batch=AUX_NUM_MINI_BATCH,
#             policy_dist_coef=POLICY_DIST_COEF,
#             value_dist_coef=VALUE_DIST_COEF,
#             device=device,
#         )

#         rollouts = SeparateRolloutStorage(
#             ROLLOUT_STEPS,
#             NUM_ENVS,
#             OBS_SHAPE,
#             device,
#         )

#         rollouts.obs[0].copy_(
#             torch.as_tensor(
#                 obs,
#                 dtype=torch.uint8,
#                 device=device,
#             )
#         )

#         rollouts.prev_actions[0, :, 0].copy_(
#             torch.as_tensor(
#                 prev_actions,
#                 device=device,
#             )
#         )

#         reward_normalizer = (
#             RewardNormalizer(
#                 NUM_ENVS,
#                 GAMMA,
#                 REWARD_NORM_CLIP,
#             )
#             if NORMALIZE_REWARD
#             else None
#         )

#         episode_returns = np.zeros(
#             NUM_ENVS,
#             dtype=np.float64,
#         )

#         episode_count = 0

#         score_steps = [
#             r["environment_steps"]
#             for r in evaluation_records
#         ]

#         scores = [
#             r["game_score"]
#             for r in evaluation_records
#         ]

#         best_score = max(scores, default=float("-inf"))

#         next_eval = (
#             start_env_steps // EVAL_EVERY + 1
#         ) * EVAL_EVERY

#         next_snapshot = (
#             start_env_steps // SNAPSHOT_EVERY + 1
#         ) * SNAPSHOT_EVERY

#         remaining_steps = TOTAL_ENV_STEPS - start_env_steps

#         steps_per_update = NUM_ENVS * ROLLOUT_STEPS

#         total_updates = math.ceil(
#             remaining_steps / steps_per_update
#         )

#         start_time = time.time()

#         print(
#             f"\nStarting optimized Separate DCPG | seed={seed}\n"
#             f"Device={device} | environments={NUM_ENVS} | "
#             f"rollout={ROLLOUT_STEPS} | "
#             f"batch={steps_per_update} | "
#             f"minibatch={MINI_BATCH_SIZE} | "
#             f"PPO minibatches={PPO_NUM_MINI_BATCH} | "
#             f"PPO epochs={PPO_EPOCHS} | "
#             f"aux epochs={AUX_EPOCHS} | "
#             f"LR={LR} | "
#             f"starting steps={start_env_steps} | "
#             f"target={TOTAL_ENV_STEPS}",
#             flush=True,
#         )

#         write_scores(
#             out_dir / "scores.csv",
#             evaluation_records,
#         )

#         plot_seed(
#             out_dir,
#             seed,
#             evaluation_records,
#         )

#         # Main training loop.

#         for update in range(1, total_updates + 1):

#             for t in range(ROLLOUT_STEPS):

#                 state = rollouts.obs[t]

#                 previous_action = rollouts.prev_actions[t]

#                 with torch.no_grad():

#                     action_tensor, log_probs, values_theta = (
#                         actor_critic.act(
#                             state,
#                             previous_action,
#                         )
#                     )

#                     values_phi = (
#                         separate_value_network.forward_critic(
#                             state,
#                             previous_action,
#                         )["value"]
#                     )

#                 action_np = (
#                     action_tensor.squeeze(-1)
#                     .cpu()
#                     .numpy()
#                     .astype(np.int64)
#                 )

#                 # Step all eight environments concurrently.

#                 step_results = list(
#                     env_workers.map(
#                         step_environment,
#                         zip(envs, action_np),
#                     )
#                 )

#                 next_obs_list = []

#                 raw_rewards = np.zeros(
#                     NUM_ENVS,
#                     dtype=np.float32,
#                 )

#                 episode_done = np.zeros(
#                     NUM_ENVS,
#                     dtype=bool,
#                 )

#                 value_done = np.zeros(
#                     NUM_ENVS,
#                     dtype=bool,
#                 )

#                 next_prev = action_np.copy()

#                 for i, result in enumerate(step_results):

#                     (
#                         next_ob,
#                         reward,
#                         done,
#                         value_terminal,
#                         info,
#                     ) = result

#                     raw_rewards[i] = reward

#                     episode_returns[i] += reward

#                     episode_done[i] = done

#                     value_done[i] = value_terminal

#                     if done:

#                         episode_count += 1

#                         print(
#                             f"Episode {episode_count} | "
#                             f"seed={seed} | env={i} | "
#                             f"raw_return={episode_returns[i]:.1f} | "
#                             f"score={int(info.get('score', 0))}",
#                             flush=True,
#                         )

#                         episode_returns[i] = 0.0

#                         next_ob, _ = envs[i].reset()

#                         next_prev[i] = 0

#                     next_obs_list.append(
#                         np.asarray(next_ob)
#                     )

#                 next_obs = np.stack(next_obs_list)

#                 train_rewards = (
#                     reward_normalizer(
#                         raw_rewards,
#                         episode_done,
#                     )
#                     if reward_normalizer
#                     else raw_rewards
#                 )

#                 masks = torch.as_tensor(
#                     (~value_done).astype(np.float32).reshape(
#                         NUM_ENVS,
#                         1,
#                     ),
#                     device=device,
#                 )

#                 rollouts.insert(
#                     obs=torch.as_tensor(
#                         next_obs,
#                         dtype=torch.uint8,
#                         device=device,
#                     ),
#                     actions=action_tensor,
#                     action_log_probs=log_probs,
#                     rewards=torch.as_tensor(
#                         train_rewards.reshape(NUM_ENVS, 1),
#                         dtype=torch.float32,
#                         device=device,
#                     ),
#                     value_preds_theta=values_theta,
#                     value_preds_phi=values_phi,
#                     masks=masks,
#                 )

#                 rollouts.prev_actions[t + 1, :, 0].copy_(
#                     torch.as_tensor(
#                         next_prev,
#                         device=device,
#                     )
#                 )

#                 obs = next_obs
#                 prev_actions = next_prev

#             # Compute returns.

#             with torch.no_grad():

#                 next_state = rollouts.obs[-1]

#                 next_prev_tensor = rollouts.prev_actions[-1]

#                 next_value_theta = (
#                     actor_critic.forward_critic(
#                         next_state,
#                         next_prev_tensor,
#                     )["value"]
#                 )

#                 next_value_phi = (
#                     separate_value_network.forward_critic(
#                         next_state,
#                         next_prev_tensor,
#                     )["value"]
#                 )

#             rollouts.compute_returns(
#                 next_value_theta,
#                 next_value_phi,
#                 GAMMA,
#                 GAE_LAMBDA,
#             )

#             rollouts.compute_advantages()

#             for name, targets in (
#                 ("theta", rollouts.returns_theta),
#                 ("phi", rollouts.returns_phi),
#             ):

#                 if not torch.isfinite(targets).all():
#                     raise FloatingPointError(
#                         f"Non-finite {name} targets at update {update}"
#                     )

#             # PPO and auxiliary updates.

#             metrics = agent.update(rollouts)

#             rollouts.after_update()

#             env_steps = min(
#                 start_env_steps + update * steps_per_update,
#                 TOTAL_ENV_STEPS,
#             )

#             # Training statistics.

#             if update % 10 == 0:

#                 applied, attempted, skipped = optimizer_summary(
#                     metrics
#                 )

#                 elapsed = max(
#                     time.time() - start_time,
#                     1e-6,
#                 )

#                 print(
#                     f"Update {update}/{total_updates} | "
#                     f"env_steps={env_steps} | "
#                     f"policy_loss={metrics['action_loss']:.5f} | "
#                     f"entropy={metrics['dist_entropy']:.4f} | "
#                     f"separate_value_loss="
#                     f"{metrics['separate_value_loss']:.3f} | "
#                     f"aux_value_loss={metrics['value_loss']:.3f} | "
#                     f"KL={metrics['policy_dist']:.6f} | "
#                     f"optimizer={applied}/{attempted} | "
#                     f"skipped={skipped} | "
#                     f"steps_per_sec={env_steps - start_env_steps:.1f}"
#                     f"/{elapsed:.1f}s",
#                     flush=True,
#                 )

#             # Evaluation.

#             if env_steps >= next_eval:

#                 policy = SeparateDCPGPolicy(
#                     actor_critic,
#                     actions,
#                 )

#                 result = play_game(
#                     policy,
#                     actions,
#                 )

#                 actor_critic.train()

#                 record = {
#                     "environment_steps": env_steps,
#                     "game_score": result["game_score"],
#                     "stages_cleared": result["stages_cleared"],
#                     "last_stage": result["last_stage"],
#                     "max_x": result["max_x"],
#                     "game_steps": result["steps"],
#                 }

#                 evaluation_records.append(record)

#                 score_steps.append(env_steps)

#                 scores.append(result["game_score"])

#                 write_scores(
#                     out_dir / "scores.csv",
#                     evaluation_records,
#                 )

#                 print(
#                     f"\nEvaluation at {env_steps}: "
#                     f"score={result['game_score']} | "
#                     f"stages={result['stages_cleared']} | "
#                     f"last={result['last_stage']} | "
#                     f"max_x={result['max_x']} | "
#                     f"steps={result['steps']}\n",
#                     flush=True,
#                 )

#                 if result["game_score"] > best_score:

#                     best_score = result["game_score"]

#                     save_separate_policy(
#                         actor_critic,
#                         separate_value_network,
#                         out_dir / "best.pt",
#                         actions,
#                     )

#                 plot_seed(
#                     out_dir,
#                     seed,
#                     evaluation_records,
#                 )

#                 next_eval += EVAL_EVERY

#             # Periodic checkpoints.

#             if env_steps >= next_snapshot:

#                 save_separate_policy(
#                     actor_critic,
#                     separate_value_network,
#                     out_dir / f"step_{env_steps:07d}.pt",
#                     actions,
#                 )

#                 next_snapshot += SNAPSHOT_EVERY

#         # Final checkpoint.

#         save_separate_policy(
#             actor_critic,
#             separate_value_network,
#             out_dir / "final.pt",
#             actions,
#         )

#         print(
#             f"Saved {(out_dir / 'final.pt').resolve()}",
#             flush=True,
#         )

#         return score_steps, scores

#     finally:

#         env_workers.shutdown(wait=True)

#         for env in envs:
#             env.close()


# # --------------------------------------------------
# # Combined three-seed learning curve
# # --------------------------------------------------

# def plot_all_seeds(results):

#     if len(results) != len(SEEDS):
#         print(
#             "Not all seeds completed. Skipping combined graph.",
#             flush=True,
#         )
#         return

#     steps = results[0][0]

#     if any(
#         result[0] != steps
#         for result in results[1:]
#     ):

#         print(
#             "Evaluation steps differ between seeds. "
#             "Skipping combined graph.",
#             flush=True,
#         )
#         return

#     all_scores = np.asarray(
#         [result[1] for result in results],
#         dtype=np.float64,
#     )

#     mean_scores = all_scores.mean(axis=0)

#     std_scores = all_scores.std(axis=0)

#     OUT_DIR.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     with open(
#         OUT_DIR / "combined_scores.csv",
#         "w",
#         newline="",
#     ) as f:

#         writer = csv.writer(f)

#         writer.writerow([
#             "environment_steps",
#             *[f"seed_{seed}" for seed in SEEDS],
#             "mean_score",
#             "std_score",
#         ])

#         for i, step in enumerate(steps):

#             writer.writerow([
#                 step,
#                 *all_scores[:, i],
#                 mean_scores[i],
#                 std_scores[i],
#             ])

#     plt.figure(figsize=(10, 6))

#     for i, seed in enumerate(SEEDS):

#         plt.plot(
#             steps,
#             all_scores[i],
#             marker="o",
#             alpha=0.5,
#             label=f"Seed {seed}",
#         )

#     plt.plot(
#         steps,
#         mean_scores,
#         marker="o",
#         linewidth=2.5,
#         label="Mean score",
#     )

#     plt.fill_between(
#         steps,
#         mean_scores - std_scores,
#         mean_scores + std_scores,
#         alpha=0.2,
#         label="Standard deviation",
#     )

#     plt.xlabel("Environment steps")
#     plt.ylabel("Game score")

#     plt.title("Optimized Separate DCPG - Three Seeds")

#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()

#     plt.savefig(
#         OUT_DIR / "combined_score_vs_environment_steps.png"
#     )

#     plt.close()


# # --------------------------------------------------
# # Main
# # --------------------------------------------------

# if __name__ == "__main__":

#     OUT_DIR.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     results = []

#     for seed in SEEDS:

#         print(
#             f"\nStarting Optimized Separate DCPG | seed={seed}\n",
#             flush=True,
#         )

#         results.append(
#             train(seed)
#         )

#     plot_all_seeds(results)

#     print(
#         "\nAll optimized Separate DCPG training runs completed.",
#         flush=True,
#     )


from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from algorithms.models import PPOModel, SeparateValueNetwork
from mario.algorithms.algorithm_implementations.separate_dcpg import SeparateDCPG
from algorithms.separate_storages import SeparateRolloutStorage
from agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
from mario.mario_env import (
    DEVICE,
    make_env,
    play_game,
    current_life,
    seed_everything,
    validate_actions,
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

SEEDS = [2, 3, 4]

TOTAL_ENV_STEPS = 5_000_000

NUM_ENVS = 8
ROLLOUT_STEPS = 256

GAMMA = 0.999
GAE_LAMBDA = 0.95

PPO_EPOCHS = 3
MINI_BATCH_SIZE = 256
PPO_NUM_MINI_BATCH = (NUM_ENVS * ROLLOUT_STEPS) // MINI_BATCH_SIZE

LR = 5e-4
ADAM_EPS = 1e-5
ENTROPY_COEF = 0.05
MAX_GRAD_NORM = 0.5
CLIP_PARAM = 0.2

VALUE_DIST_COEF = 1.0
POLICY_DIST_COEF = 1.0

BUFFER_SIZE = 32
N_PI = 32
AUX_FREQ = N_PI
AUX_EPOCHS = 6
AUX_NUM_MINI_BATCH = 16

NORMALIZE_REWARD = True
REWARD_NORM_CLIP = 10.0

PRETRAINED_PATH = Path("pretrained.pt")

START = "1-1"
ONE_STAGE = False

EVAL_EVERY = 50_000
SNAPSHOT_EVERY = 100_000

OUT_DIR = Path("submission_separate_dcpg_5M_optimized")

OBS_SHAPE = (4, 64, 84)


# --------------------------------------------------
# Parallel environment execution
# --------------------------------------------------

def step_environment(args):
    env, action = args

    life_before = current_life(env)

    next_obs, reward, terminated, truncated, info = env.step(
        int(action)
    )

    life_after = current_life(env)

    done = bool(terminated or truncated)

    life_lost = (
        life_after != life_before
        and (life_after == 255 or life_after < life_before)
    )

    value_done = done or life_lost

    return (
        np.asarray(next_obs),
        float(reward),
        done,
        value_done,
        info,
    )


# --------------------------------------------------
# Reward normalization
# --------------------------------------------------

class RewardNormalizer:

    def __init__(self, num_envs, gamma, clip=10.0):
        self.ret = np.zeros(num_envs, dtype=np.float64)
        self.gamma = gamma
        self.clip = clip
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def __call__(self, rewards, episode_done):

        self.ret = self.ret * self.gamma + rewards

        batch_mean = self.ret.mean()
        batch_var = self.ret.var()
        batch_count = len(self.ret)

        delta = batch_mean - self.mean
        total = self.count + batch_count

        self.mean += delta * batch_count / total

        self.var = (
            self.var * self.count
            + batch_var * batch_count
            + delta * delta * self.count * batch_count / total
        ) / total

        self.count = total

        self.ret[episode_done] = 0.0

        return np.clip(
            rewards / np.sqrt(self.var + 1e-8),
            -self.clip,
            self.clip,
        ).astype(np.float32)


# --------------------------------------------------
# Checkpoint initialization
# --------------------------------------------------

def load_pretrained_actions(path):

    if not path.is_file():
        repo_checkpoint = Path(__file__).resolve().parent.parent / path.name

        if repo_checkpoint.is_file():
            path = repo_checkpoint
        else:
            raise FileNotFoundError(
                f"Could not find pretrained checkpoint: {path}"
            )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if "online_state_dict" not in checkpoint or "actions" not in checkpoint:
        raise ValueError("Invalid pretrained DDQN checkpoint.")

    actions = validate_actions(checkpoint["actions"])

    if int(checkpoint["action_dim"]) != len(actions):
        raise ValueError("Checkpoint action dimension mismatch.")

    if len(actions) != 7:
        raise ValueError("Expected seven Mario actions.")

    return checkpoint, actions


def initialize_from_ddqn(
    actor_critic,
    separate_value_network,
    checkpoint,
):

    state = checkpoint["online_state_dict"]

    actor_critic.encoder.load_ddqn_pretrained(state)

    separate_value_network.encoder.load_ddqn_pretrained(state)

    print(
        "Initialized both encoders from pretrained DDQN.",
        flush=True,
    )


# --------------------------------------------------
# Logging and plotting
# --------------------------------------------------

def optimizer_summary(metrics):

    stats = metrics["optimizer_stats"]

    attempted = sum(x["attempted"] for x in stats.values())

    applied = sum(x["applied"] for x in stats.values())

    skipped = sum(
        x[k]
        for x in stats.values()
        for k in (
            "skipped_loss",
            "skipped_grad",
            "skipped_no_grad",
            "skipped_norm",
        )
    )

    return applied, attempted, skipped


def write_scores(path, records):

    fields = [
        "environment_steps",
        "game_score",
        "stages_cleared",
        "last_stage",
        "max_x",
        "game_steps",
    ]

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()

        writer.writerows(records)


def plot_seed(out_dir, seed, records):

    if not records:
        return

    steps = [r["environment_steps"] for r in records]

    scores = [r["game_score"] for r in records]

    plt.figure(figsize=(9, 5))

    plt.plot(
        steps,
        scores,
        marker="o",
        label=f"Seed {seed}",
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Game score")

    plt.title(f"Optimized Separate DCPG - Seed {seed}")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        out_dir / "score_vs_environment_steps.png"
    )

    plt.close()


# --------------------------------------------------
# Training
# --------------------------------------------------

def train(seed):

    seed_everything(seed)

    device = torch.device(DEVICE)

    out_dir = OUT_DIR / f"seed_{seed}"

    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {out_dir}. "
            "Choose a new output directory before training."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Every seed starts fresh from the pretrained DDQN checkpoint.

    checkpoint, actions = load_pretrained_actions(
        PRETRAINED_PATH
    )

    num_actions = len(actions)

    # Create independent Mario environments.

    envs = [
        make_env(
            start=START,
            one_stage=ONE_STAGE,
            actions=actions,
            shaped=True,
        )
        for _ in range(NUM_ENVS)
    ]

    # One worker per environment.

    env_workers = ThreadPoolExecutor(
        max_workers=NUM_ENVS
    )

    try:

        reset_results = [env.reset() for env in envs]

        obs = np.stack([
            np.asarray(x[0])
            for x in reset_results
        ])

        prev_actions = np.zeros(
            NUM_ENVS,
            dtype=np.int64,
        )

        actor_critic = PPOModel(
            OBS_SHAPE,
            num_actions,
            shared=True,
        ).to(device)

        separate_value_network = SeparateValueNetwork(
            OBS_SHAPE,
            num_actions,
        ).to(device)

        initialize_from_ddqn(
            actor_critic,
            separate_value_network,
            checkpoint,
        )

        agent = SeparateDCPG(
            actor_critic=actor_critic,
            separate_value_network=separate_value_network,
            clip_param=CLIP_PARAM,
            ppo_epoch=PPO_EPOCHS,
            num_mini_batch=PPO_NUM_MINI_BATCH,
            entropy_coef=ENTROPY_COEF,
            lr=LR,
            eps=ADAM_EPS,
            max_grad_norm=MAX_GRAD_NORM,
            buffer_size=BUFFER_SIZE,
            aux_epoch=AUX_EPOCHS,
            aux_freq=AUX_FREQ,
            aux_num_mini_batch=AUX_NUM_MINI_BATCH,
            policy_dist_coef=POLICY_DIST_COEF,
            value_dist_coef=VALUE_DIST_COEF,
            device=device,
        )

        rollouts = SeparateRolloutStorage(
            ROLLOUT_STEPS,
            NUM_ENVS,
            OBS_SHAPE,
            device,
        )

        rollouts.obs[0].copy_(
            torch.as_tensor(
                obs,
                dtype=torch.uint8,
                device=device,
            )
        )

        rollouts.prev_actions[0, :, 0].copy_(
            torch.as_tensor(
                prev_actions,
                device=device,
            )
        )

        reward_normalizer = (
            RewardNormalizer(
                NUM_ENVS,
                GAMMA,
                REWARD_NORM_CLIP,
            )
            if NORMALIZE_REWARD
            else None
        )

        episode_returns = np.zeros(
            NUM_ENVS,
            dtype=np.float64,
        )

        episode_count = 0

        evaluation_records = []

        score_steps = []
        scores = []

        best_score = float("-inf")

        next_eval = EVAL_EVERY
        next_snapshot = SNAPSHOT_EVERY

        steps_per_update = NUM_ENVS * ROLLOUT_STEPS

        total_updates = math.ceil(
            TOTAL_ENV_STEPS / steps_per_update
        )

        start_time = time.time()

        print(
            f"\nStarting optimized Separate DCPG | seed={seed}\n"
            f"Device={device} | environments={NUM_ENVS} | "
            f"rollout={ROLLOUT_STEPS} | "
            f"batch={steps_per_update} | "
            f"minibatch={MINI_BATCH_SIZE} | "
            f"PPO minibatches={PPO_NUM_MINI_BATCH} | "
            f"PPO epochs={PPO_EPOCHS} | "
            f"aux epochs={AUX_EPOCHS} | "
            f"LR={LR} | "
            f"target={TOTAL_ENV_STEPS}",
            flush=True,
        )

        # --------------------------------------------------
        # Main training loop
        # --------------------------------------------------

        for update in range(1, total_updates + 1):

            for t in range(ROLLOUT_STEPS):

                state = rollouts.obs[t]

                previous_action = rollouts.prev_actions[t]

                with torch.no_grad():

                    action_tensor, log_probs, values_theta = (
                        actor_critic.act(
                            state,
                            previous_action,
                        )
                    )

                    values_phi = (
                        separate_value_network.forward_critic(
                            state,
                            previous_action,
                        )["value"]
                    )

                action_np = (
                    action_tensor.squeeze(-1)
                    .cpu()
                    .numpy()
                    .astype(np.int64)
                )

                # Execute the eight environment steps concurrently.

                step_results = list(
                    env_workers.map(
                        step_environment,
                        zip(envs, action_np),
                    )
                )

                next_obs_list = []

                raw_rewards = np.zeros(
                    NUM_ENVS,
                    dtype=np.float32,
                )

                episode_done = np.zeros(
                    NUM_ENVS,
                    dtype=bool,
                )

                value_done = np.zeros(
                    NUM_ENVS,
                    dtype=bool,
                )

                next_prev = action_np.copy()

                # Process results in their original environment order.

                for i, result in enumerate(step_results):

                    (
                        next_ob,
                        reward,
                        done,
                        value_terminal,
                        info,
                    ) = result

                    raw_rewards[i] = reward

                    episode_returns[i] += reward

                    episode_done[i] = done

                    value_done[i] = value_terminal

                    if done:

                        episode_count += 1

                        print(
                            f"Episode {episode_count} | "
                            f"seed={seed} | env={i} | "
                            f"raw_return={episode_returns[i]:.1f} | "
                            f"score={int(info.get('score', 0))}",
                            flush=True,
                        )

                        episode_returns[i] = 0.0

                        # Reset in the main thread, as in the original code.

                        next_ob, _ = envs[i].reset()

                        next_prev[i] = 0

                    next_obs_list.append(
                        np.asarray(next_ob)
                    )

                next_obs = np.stack(next_obs_list)

                train_rewards = (
                    reward_normalizer(
                        raw_rewards,
                        episode_done,
                    )
                    if reward_normalizer
                    else raw_rewards
                )

                masks = torch.as_tensor(
                    (~value_done).astype(np.float32).reshape(
                        NUM_ENVS,
                        1,
                    ),
                    device=device,
                )

                rollouts.insert(
                    obs=torch.as_tensor(
                        next_obs,
                        dtype=torch.uint8,
                        device=device,
                    ),
                    actions=action_tensor,
                    action_log_probs=log_probs,
                    rewards=torch.as_tensor(
                        train_rewards.reshape(NUM_ENVS, 1),
                        dtype=torch.float32,
                        device=device,
                    ),
                    value_preds_theta=values_theta,
                    value_preds_phi=values_phi,
                    masks=masks,
                )

                rollouts.prev_actions[t + 1, :, 0].copy_(
                    torch.as_tensor(
                        next_prev,
                        device=device,
                    )
                )

                obs = next_obs
                prev_actions = next_prev

            # --------------------------------------------------
            # Compute returns
            # --------------------------------------------------

            with torch.no_grad():

                next_state = rollouts.obs[-1]

                next_prev_tensor = rollouts.prev_actions[-1]

                next_value_theta = (
                    actor_critic.forward_critic(
                        next_state,
                        next_prev_tensor,
                    )["value"]
                )

                next_value_phi = (
                    separate_value_network.forward_critic(
                        next_state,
                        next_prev_tensor,
                    )["value"]
                )

            rollouts.compute_returns(
                next_value_theta,
                next_value_phi,
                GAMMA,
                GAE_LAMBDA,
            )

            rollouts.compute_advantages()

            for name, targets in (
                ("theta", rollouts.returns_theta),
                ("phi", rollouts.returns_phi),
            ):

                if not torch.isfinite(targets).all():
                    raise FloatingPointError(
                        f"Non-finite {name} return targets at update {update}"
                    )

            # --------------------------------------------------
            # PPO and auxiliary updates
            # --------------------------------------------------

            metrics = agent.update(rollouts)

            rollouts.after_update()

            # The final rollout is rounded up to a complete batch.
            env_steps = update * steps_per_update

            # --------------------------------------------------
            # Training statistics
            # --------------------------------------------------

            if update % 10 == 0:

                applied, attempted, skipped = optimizer_summary(
                    metrics
                )

                elapsed = max(
                    time.time() - start_time,
                    1e-6,
                )

                new_steps = env_steps

                print(
                    f"Update {update}/{total_updates} | "
                    f"env_steps={env_steps} | "
                    f"policy_loss={metrics['action_loss']:.5f} | "
                    f"entropy={metrics['dist_entropy']:.4f} | "
                    f"separate_value_loss="
                    f"{metrics['separate_value_loss']:.3f} | "
                    f"aux_value_loss={metrics['value_loss']:.3f} | "
                    f"KL={metrics['policy_dist']:.6f} | "
                    f"optimizer={applied}/{attempted} | "
                    f"skipped={skipped} | "
                    f"steps_per_sec={new_steps / elapsed:.1f}",
                    flush=True,
                )

            # --------------------------------------------------
            # Evaluation
            # --------------------------------------------------

            if env_steps >= next_eval or update == total_updates:

                policy = SeparateDCPGPolicy(
                    actor_critic,
                    actions,
                )

                result = play_game(
                    policy,
                    actions,
                )

                actor_critic.train()

                record = {
                    "environment_steps": env_steps,
                    "game_score": result["game_score"],
                    "stages_cleared": result["stages_cleared"],
                    "last_stage": result["last_stage"],
                    "max_x": result["max_x"],
                    "game_steps": result["steps"],
                }

                evaluation_records.append(record)

                score_steps.append(env_steps)

                scores.append(result["game_score"])

                write_scores(
                    out_dir / "scores.csv",
                    evaluation_records,
                )

                print(
                    f"\nEvaluation at {env_steps}: "
                    f"score={result['game_score']} | "
                    f"stages={result['stages_cleared']} | "
                    f"last={result['last_stage']} | "
                    f"max_x={result['max_x']} | "
                    f"steps={result['steps']}\n",
                    flush=True,
                )

                if result["game_score"] > best_score:

                    best_score = result["game_score"]

                    save_separate_policy(
                        actor_critic,
                        separate_value_network,
                        out_dir / "best.pt",
                        actions,
                    )

                plot_seed(
                    out_dir,
                    seed,
                    evaluation_records,
                )

                while next_eval <= env_steps:
                    next_eval += EVAL_EVERY

            # --------------------------------------------------
            # Periodic checkpoints
            # --------------------------------------------------

            if env_steps >= next_snapshot:

                save_separate_policy(
                    actor_critic,
                    separate_value_network,
                    out_dir / f"step_{env_steps:07d}.pt",
                    actions,
                )

                while next_snapshot <= env_steps:
                    next_snapshot += SNAPSHOT_EVERY

        # --------------------------------------------------
        # Final checkpoint
        # --------------------------------------------------

        save_separate_policy(
            actor_critic,
            separate_value_network,
            out_dir / "final.pt",
            actions,
        )

        print(
            f"Saved {(out_dir / 'final.pt').resolve()}",
            flush=True,
        )

        return score_steps, scores

    finally:

        # Shut down workers and close every environment.

        env_workers.shutdown(wait=True)

        for env in envs:
            env.close()


# --------------------------------------------------
# Combined three-seed learning curve
# --------------------------------------------------

def plot_all_seeds(results):

    if len(results) != len(SEEDS):
        print(
            "Not all seeds completed. Skipping combined graph.",
            flush=True,
        )
        return

    steps = results[0][0]

    if any(
        result[0] != steps
        for result in results[1:]
    ):

        print(
            "Evaluation steps differ between seeds. "
            "Skipping combined graph.",
            flush=True,
        )
        return

    all_scores = np.asarray(
        [result[1] for result in results],
        dtype=np.float64,
    )

    mean_scores = all_scores.mean(axis=0)

    std_scores = all_scores.std(axis=0)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUT_DIR / "combined_scores.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "environment_steps",
            *[f"seed_{seed}" for seed in SEEDS],
            "mean_score",
            "std_score",
        ])

        for i, step in enumerate(steps):

            writer.writerow([
                step,
                *all_scores[:, i],
                mean_scores[i],
                std_scores[i],
            ])

    plt.figure(figsize=(10, 6))

    for i, seed in enumerate(SEEDS):

        plt.plot(
            steps,
            all_scores[i],
            marker="o",
            alpha=0.5,
            label=f"Seed {seed}",
        )

    plt.plot(
        steps,
        mean_scores,
        marker="o",
        linewidth=2.5,
        label="Mean score",
    )

    plt.fill_between(
        steps,
        mean_scores - std_scores,
        mean_scores + std_scores,
        alpha=0.2,
        label="Standard deviation",
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Game score")

    plt.title("Optimized Separate DCPG - Three Seeds")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "combined_score_vs_environment_steps.png"
    )

    plt.close()


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for seed in SEEDS:

        print(
            f"\nStarting Optimized Separate DCPG | seed={seed}\n",
            flush=True,
        )

        results.append(
            train(seed)
        )

    plot_all_seeds(results)

    print(
        "\nAll optimized Separate DCPG training runs completed.",
        flush=True,
    )
