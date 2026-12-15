import functools
import operator
import time

import gymnasium as gym
import numpy as np
import torch as t
from torch import nn

t.set_num_threads(2)


def expert(x):
    return int(x[2] + 0.18 * x[3] + 0.012 * x[0] + 0.025 * x[1] > 0)


def episode(seed: int, policy, noise=0.0, beta=0.0, label=True):
    env = gym.make("CartPole-v1")
    x, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    traj = []
    while True:
        obs = x + rng.normal(size=4) * noise
        target = expert(obs) if label else None
        a = target if beta and rng.random() < beta else policy(obs)
        x, reward, end, cut, _ = env.step(a)
        traj.append([obs.tolist(), a, target, float(reward), bool(end), bool(cut)])
        if end or cut:
            break
    env.close()
    return traj


def fit(data):
    x = t.tensor([v[0] for v in data])
    y = t.tensor([v[2] for v in data])
    mu = x.mean(0)
    std = x.std(0).clamp_min(0.001)
    net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    opt = t.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(55):
        loss = nn.functional.cross_entropy(net((x - mu) / std), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    def act(z):
        with t.no_grad():
            return net((t.tensor(z, dtype=t.float32) - mu) / std).argmax().item()

    return act, loss.item()


def check():
    a = episode(5, expert)
    assert a == episode(5, expert) and len(a) > 100
    assert a[-1][-1] or a[-1][-2]


def run(size: int = 5):
    if size > 30:
        raise ValueError("Maximum 30 episodes")
    t.manual_seed(9)
    rng = np.random.default_rng(23)
    demos = [episode(i, expert) for i in range(size)]
    rows = []
    plot = {}
    replay = {}

    def assess(name, policy, budget=0):
        clean = [episode(i, policy) for i in range(500, 508)]
        rewards = np.array(list(map(len, clean)))
        noisy = [len(episode(i, policy, 0.02)) for i in range(500, 508)]
        replay[name] = clean[0]
        if name != "BC one":
            plot[name] = [v[0][2] for v in clean[0]]
        start = time.perf_counter()
        for _ in range(200):
            policy(np.zeros(4))
        rows.append(
            {
                "policy": name,
                "mean": rewards.mean().item(),
                "median": float(np.median(rewards)),
                "variance": rewards.var().item(),
                "success": (rewards == 500).mean().item(),
                "agreement": float(np.mean([v[1] == v[2] for ep in clean for v in ep])),
                "noisy": float(np.mean(noisy)),
                "labels": budget,
                "cpu_us": (time.perf_counter() - start) * 5000,
            }
        )

    assess("Random", lambda _: int(rng.integers(2)))
    assess("Expert", expert)
    assess("BC one", fit(demos[0])[0], len(demos[0]))
    data = functools.reduce(operator.iadd, demos, [])
    policy, bc = fit(data)
    assess("BC", policy, len(data))
    queries = 0
    for i in range(2):
        traj = episode(100 + i, policy, beta=0.2 / (1 + i))
        queries += len(traj)
        data.extend(traj)
        policy, loss = fit(data)
        assess("DAgger " + str(i + 1), policy, len(data))
    del plot["DAgger 1"]
    return {
        "rows": rows,
        "device": "CPU • CartPole-v1",
        "plot": plot,
        "record": demos,
        "replay": replay,
        "evaluate": rows,
        "compare": rows,
        "train-bc": bc,
        "train-dagger": loss,
        "additional_queries": queries,
    }
