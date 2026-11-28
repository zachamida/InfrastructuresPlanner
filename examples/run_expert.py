"""Evaluate the built-in expert decision maker and save a policy plot.

Usage:
    python examples/run_expert.py --level 2 --episodes 1
"""
import argparse

from InfrastructuresPlanner.envs import InfraPlannerEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=2, help="0: element, 1: category, 2: bridge, 3: network")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--discrete", action="store_true", help="binary action space")
    args = parser.parse_args()

    env = InfraPlannerEnv(infra_lvl=args.level, discrete_actions=args.discrete)
    results = env.test_env(episodes_num=args.episodes)
    print(results)
