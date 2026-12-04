
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from mario.mario_env import make_env, current_life
from mario.agent import ACTIONS

NUM_ENVS = 8
STEPS_PER_ENV = 250
REPEATS = 3


def make_environments():
    envs = [
        make_env(
            start="1-1",
            one_stage=False,
            actions=ACTIONS,
            shaped=True,
        )
        for _ in range(NUM_ENVS)
    ]

    observations = []
    for env in envs:
        obs, _ = env.reset()
        observations.append(np.asarray(obs))

    return envs, observations


def step_environment(args):
    env, action = args

    life_before = current_life(env)
    obs, reward, terminated, truncated, info = env.step(action)
    life_after = current_life(env)

    done = terminated or truncated or (
        life_after != life_before
        and (life_after == 255 or life_after < life_before)
    )

    if terminated or truncated:
        obs, _ = env.reset()

    return np.asarray(obs), done


def benchmark(threaded):
    envs, observations = make_environments()
    previous_actions = np.zeros(NUM_ENVS, dtype=np.int64)

    executor = ThreadPoolExecutor(max_workers=NUM_ENVS) if threaded else None

    start = time.perf_counter()

    try:
        for _ in range(STEPS_PER_ENV):
            actions = previous_actions.copy()

            if threaded:
                results = list(executor.map(
                    step_environment,
                    zip(envs, actions)
                ))
            else:
                results = [
                    step_environment((envs[i], actions[i]))
                    for i in range(NUM_ENVS)
                ]

            observations = [result[0] for result in results]

        elapsed = time.perf_counter() - start

    finally:
        if executor:
            executor.shutdown(wait=True)

        for env in envs:
            env.close()

    total_steps = NUM_ENVS * STEPS_PER_ENV
    return elapsed, total_steps / elapsed


if __name__ == "__main__":
    # Warm-up
    print("Warming up...", flush=True)
    benchmark(False)
    benchmark(True)

    sequential_times = []
    threaded_times = []

    for repeat in range(REPEATS):
        print(f"\nBenchmark {repeat + 1}/{REPEATS}", flush=True)

        seq_time, seq_speed = benchmark(False)
        thread_time, thread_speed = benchmark(True)

        sequential_times.append(seq_speed)
        threaded_times.append(thread_speed)

        print(f"Sequential: {seq_speed:.2f} steps/sec")
        print(f"Threaded:   {thread_speed:.2f} steps/sec")
        print(f"Speedup:    {thread_speed / seq_speed:.2f}x")

    seq_avg = np.mean(sequential_times)
    thread_avg = np.mean(threaded_times)

    print("\n========== FINAL RESULTS ==========")
    print(f"Sequential average: {seq_avg:.2f} steps/sec")
    print(f"Threaded average:   {thread_avg:.2f} steps/sec")
    print(f"Overall speedup:    {thread_avg / seq_avg:.2f}x")