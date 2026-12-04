from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from mario.algorithms.models import PPOModel, SeparateValueNetwork
from mario.algorithms.separate_dcpg.separate_dcpg import SeparateDCPG
from mario.algorithms.separate_dcpg.separate_storages import SeparateRolloutStorage
from mario.agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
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
