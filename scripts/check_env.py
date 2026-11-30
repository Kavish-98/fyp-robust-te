"""Phase 0 environment check.

Run from the project root:  python scripts/check_env.py

It confirms four things the rest of the project depends on:
  1. every package imports, and prints its version (for the thesis appendix)
  2. CVXPY can call the HiGHS solver and gets the right answer on a tiny LP
  3. NetworkX can find k shortest paths (needed for candidate paths in Phase 1)
  4. Stable-Baselines3 PPO can train for a few steps on the CPU
"""

import platform
import sys
import time


def check_imports():
    import cvxpy
    import gymnasium
    import highspy  # noqa: F401  (imported only to prove it is installed)
    import matplotlib
    import networkx
    import numpy
    import pandas
    import scipy
    import stable_baselines3
    import torch

    print(f"Python            {sys.version.split()[0]}  ({platform.system()} {platform.release()})")
    for mod in (numpy, pandas, scipy, networkx, matplotlib, cvxpy, gymnasium, torch, stable_baselines3):
        print(f"{mod.__name__:<18}{mod.__version__}")
    print(f"torch CUDA        {torch.cuda.is_available()}  (False is expected on your laptop)")


def check_lp():
    """Tiny LP with a known answer: max x + y  s.t. x + 2y <= 4, 3x + y <= 6, x, y >= 0.
    The optimum is x = 1.6, y = 1.2, objective 2.8."""
    import cvxpy as cp

    if "HIGHS" not in cp.installed_solvers():
        raise RuntimeError(f"HiGHS not available to CVXPY. Installed solvers: {cp.installed_solvers()}")

    x, y = cp.Variable(), cp.Variable()
    prob = cp.Problem(cp.Maximize(x + y), [x + 2 * y <= 4, 3 * x + y <= 6, x >= 0, y >= 0])
    t0 = time.perf_counter()
    prob.solve(solver=cp.HIGHS)
    dt = time.perf_counter() - t0
    assert abs(prob.value - 2.8) < 1e-6, f"LP gave {prob.value}, expected 2.8"
    print(f"LP (CVXPY+HiGHS)  OK  objective={prob.value:.4f}  ({dt*1000:.0f} ms)")


def check_paths():
    """A 4-node ring: from 0 to 2 there are exactly two simple paths of equal hop count."""
    import itertools

    import networkx as nx

    g = nx.cycle_graph(4)
    paths = list(itertools.islice(nx.shortest_simple_paths(g, 0, 2), 3))
    assert len(paths) == 2, paths
    print(f"k-shortest paths  OK  0->2: {paths}")


def check_ppo():
    """Train PPO for 2,048 steps on CartPole. This only proves the RL stack runs;
    the score itself means nothing yet."""
    import gymnasium as gym
    from stable_baselines3 import PPO

    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=64, seed=0, device="cpu", verbose=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=2048)
    dt = time.perf_counter() - t0
    print(f"PPO (SB3, CPU)    OK  2,048 steps in {dt:.1f} s  ({2048/dt:.0f} steps/s)")


if __name__ == "__main__":
    for name, fn in [("imports", check_imports), ("LP", check_lp), ("paths", check_paths), ("PPO", check_ppo)]:
        print(f"\n--- {name} ---")
        fn()
    print("\nAll checks passed.")
