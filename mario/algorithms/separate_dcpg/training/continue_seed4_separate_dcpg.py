
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import shutil
import time

import numpy as np
import torch

import optimized_train_separate_dcpg as base

from mario.algorithms.models import PPOModel, SeparateValueNetwork
from mario.algorithms.separate_dcpg.separate_dcpg import SeparateDCPG
from mario.algorithms.separate_dcpg.separate_storages import SeparateRolloutStorage
from mario.agent import ACTIONS as DEFAULT_ACTIONS, SeparateDCPGPolicy, save_separate_policy
from mario.mario_env import (
    DEVICE,
    make_env,
    play_game,
    seed_everything,
    validate_actions,
)


# --------------------------------------------------
# Continuation configuration
# --------------------------------------------------

SEED = 4

START_ENV_STEPS = 3_500_032
TARGET_ENV_STEPS = 5_000_000

CHECKPOINT_PATH = Path(
    "submission_separate_dcpg_5M_optimized/seed_4/step_3500032.pt"
)

ORIGINAL_SCORES = Path(
    "submission_separate_dcpg_5M_optimized/seed_4/scores.csv"
)

ORIGINAL_BEST = Path(
    "submission_separate_dcpg_5M_optimized/seed_4/best.pt"
)

OUT_DIR = Path(
    "submission_separate_dcpg_5M_seed4_continued"
)

OBS_SHAPE = (4, 64, 84)


# --------------------------------------------------
# Read original evaluation results
# --------------------------------------------------

def read_previous_scores(path):

    records = []

    with open(path, newline="") as f:
        for row in csv.DictReader(f):

            steps = int(row["environment_steps"])

            # Only retain evaluations at or before the
            # checkpoint being used for continuation.
            if steps > START_ENV_STEPS:
                continue

            records.append({
                "environment_steps": steps,
                "game_score": int(row["game_score"]),
                "stages_cleared": int(row["stages_cleared"]),
                "last_stage": row["last_stage"],
                "max_x": int(row["max_x"]),
                "game_steps": int(row["game_steps"]),
            })

    return records


# --------------------------------------------------
# Training continuation
# --------------------------------------------------

def train():

    seed_everything(SEED)

    device = torch.device(DEVICE)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not ORIGINAL_SCORES.is_file():
        raise FileNotFoundError(ORIGINAL_SCORES)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the existing Separate DCPG checkpoint.

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("algorithm") != "separate_dcpg":
        raise ValueError("Invalid Separate DCPG checkpoint.")

    if tuple(checkpoint["obs_shape"]) != OBS_SHAPE:
        raise ValueError("Observation shape mismatch.")

    actions = validate_actions(checkpoint["actions"])
    num_actions = len(actions)

    if num_actions != 7:
        raise ValueError("Expected seven Mario actions.")

    # Load both trained networks.

    actor_critic = PPOModel(
        OBS_SHAPE,
        num_actions,
        shared=True,
    ).to(device)

    separate_value_network = SeparateValueNetwork(
        OBS_SHAPE,
        num_actions,
    ).to(device)

    actor_critic.load_state_dict(
        checkpoint["actor_critic_state_dict"]
    )

    separate_value_network.load_state_dict(
        checkpoint["separate_value_state_dict"]
    )

    print("Loaded both networks from Seed 4 checkpoint.", flush=True)

    # Preserve the original best model separately.

    if ORIGINAL_BEST.is_file():
        shutil.copy2(
            ORIGINAL_BEST,
            OUT_DIR / "best.pt",
        )

    # Preserve evaluations only up to the checkpoint.

    evaluation_records = read_previous_scores(
        ORIGINAL_SCORES
    )

    base.write_scores(
        OUT_DIR / "scores.csv",
        evaluation_records,
    )

    score_steps = [
        r["environment_steps"]
        for r in evaluation_records
    ]

    scores = [
        r["game_score"]
        for r in evaluation_records
    ]

    best_score = max(
        scores,
        default=float("-inf"),
    )

    base.plot_seed(
        OUT_DIR,
        SEED,
        evaluation_records,
    )

    # Save a copy of the starting checkpoint.

    save_separate_policy(
        actor_critic,
        separate_value_network,
        OUT_DIR / "step_3500032.pt",
        actions,
    )

    # --------------------------------------------------
    # Environment initialization
    # --------------------------------------------------

    NUM_ENVS = base.NUM_ENVS
    ROLLOUT_STEPS = base.ROLLOUT_STEPS
    steps_per_update = NUM_ENVS * ROLLOUT_STEPS

    envs = [
        make_env(
            start=base.START,
            one_stage=base.ONE_STAGE,
            actions=actions,
            shaped=True,
        )
        for _ in range(NUM_ENVS)
    ]

    env_workers = ThreadPoolExecutor(
        max_workers=NUM_ENVS
    )

    try:

        reset_results = [
            env.reset()
            for env in envs
        ]

        obs = np.stack([
            np.asarray(x[0])
            for x in reset_results
        ])

        prev_actions = np.zeros(
            NUM_ENVS,
            dtype=np.int64,
        )

        # --------------------------------------------------
        # Initialize DCPG optimizer
        # --------------------------------------------------

        agent = SeparateDCPG(
            actor_critic=actor_critic,
            separate_value_network=separate_value_network,
            clip_param=base.CLIP_PARAM,
            ppo_epoch=base.PPO_EPOCHS,
            num_mini_batch=base.PPO_NUM_MINI_BATCH,
            entropy_coef=base.ENTROPY_COEF,
            lr=base.LR,
            eps=base.ADAM_EPS,
            max_grad_norm=base.MAX_GRAD_NORM,
            buffer_size=base.BUFFER_SIZE,
            aux_epoch=base.AUX_EPOCHS,
            aux_freq=base.AUX_FREQ,
            aux_num_mini_batch=base.AUX_NUM_MINI_BATCH,
            policy_dist_coef=base.POLICY_DIST_COEF,
            value_dist_coef=base.VALUE_DIST_COEF,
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
            base.RewardNormalizer(
                NUM_ENVS,
                base.GAMMA,
                base.REWARD_NORM_CLIP,
            )
            if base.NORMALIZE_REWARD
            else None
        )

        episode_returns = np.zeros(
            NUM_ENVS,
            dtype=np.float64,
        )

        episode_count = 0

        # Resume evaluation and checkpoint schedules.

        next_eval = (
            START_ENV_STEPS // base.EVAL_EVERY + 1
        ) * base.EVAL_EVERY

        next_snapshot = (
            START_ENV_STEPS // base.SNAPSHOT_EVERY + 1
        ) * base.SNAPSHOT_EVERY

        remaining_steps = TARGET_ENV_STEPS - START_ENV_STEPS

        total_updates = math.ceil(
            remaining_steps / steps_per_update
        )

        start_time = time.time()

        print(
            "\nContinuing Optimized Separate DCPG | Seed 4\n"
            f"Device={device} | environments={NUM_ENVS} | "
            f"rollout={ROLLOUT_STEPS} | "
            f"batch={steps_per_update} | "
            f"minibatch={base.MINI_BATCH_SIZE} | "
            f"PPO epochs={base.PPO_EPOCHS} | "
            f"aux epochs={base.AUX_EPOCHS} | "
            f"LR={base.LR} | "
            f"starting steps={START_ENV_STEPS} | "
            f"target={TARGET_ENV_STEPS} | "
            f"remaining={remaining_steps}",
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

                # Concurrent environment execution.

                step_results = list(
                    env_workers.map(
                        base.step_environment,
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
                            f"seed={SEED} | env={i} | "
                            f"raw_return={episode_returns[i]:.1f} | "
                            f"score={int(info.get('score', 0))}",
                            flush=True,
                        )

                        episode_returns[i] = 0.0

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

            # Compute returns.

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
                base.GAMMA,
                base.GAE_LAMBDA,
            )

            rollouts.compute_advantages()

            for name, targets in (
                ("theta", rollouts.returns_theta),
                ("phi", rollouts.returns_phi),
            ):

                if not torch.isfinite(targets).all():
                    raise FloatingPointError(
                        f"Non-finite {name} targets at update {update}"
                    )

            # DCPG update.

            metrics = agent.update(rollouts)

            rollouts.after_update()

            env_steps = min(
                START_ENV_STEPS + update * steps_per_update,
                START_ENV_STEPS + total_updates * steps_per_update,
            )

            # Training statistics.

            if update % 10 == 0:

                applied, attempted, skipped = (
                    base.optimizer_summary(metrics)
                )

                elapsed = max(
                    time.time() - start_time,
                    1e-6,
                )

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
                    f"steps_per_sec={(env_steps - START_ENV_STEPS) / elapsed:.1f}",
                    flush=True,
                )

            # Evaluation.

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

                base.write_scores(
                    OUT_DIR / "scores.csv",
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
                        OUT_DIR / "best.pt",
                        actions,
                    )

                base.plot_seed(
                    OUT_DIR,
                    SEED,
                    evaluation_records,
                )

                while next_eval <= env_steps:
                    next_eval += base.EVAL_EVERY

            # Periodic checkpoints.

            if env_steps >= next_snapshot:

                save_separate_policy(
                    actor_critic,
                    separate_value_network,
                    OUT_DIR / f"step_{env_steps:07d}.pt",
                    actions,
                )

                while next_snapshot <= env_steps:
                    next_snapshot += base.SNAPSHOT_EVERY

        # Final checkpoint.

        save_separate_policy(
            actor_critic,
            separate_value_network,
            OUT_DIR / "final.pt",
            actions,
        )

        print(
            f"\nSeed 4 continuation completed.\n"
            f"Saved: {(OUT_DIR / 'final.pt').resolve()}",
            flush=True,
        )

    finally:

        env_workers.shutdown(wait=True)

        for env in envs:
            env.close()


if __name__ == "__main__":
    train()
