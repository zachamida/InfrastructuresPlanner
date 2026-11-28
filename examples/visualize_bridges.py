"""Run the built-in expert for one episode and save the health dashboards of every simulated bridge.

Usage:
    python examples/visualize_bridges.py --level 3 --out figures
"""
import argparse

from InfrastructuresPlanner.envs import InfraPlannerEnv, RecordBridgeHealth

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=3, help="0: element, 1: category, 2: bridge, 3: network")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="figures", help="directory of the saved figures")
    parser.add_argument("--animate", action="store_true", help="also save the layered heatmap of each bridge as a GIF")
    parser.add_argument("--live", action="store_true", help="show the layered heatmap live (needs a display)")
    args = parser.parse_args()

    env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=args.level), save_dir=args.out,
                             save_animations=args.animate, live=args.live)
    obs, _ = env.reset(seed=args.seed)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.unwrapped.expert_action(obs))
        done = terminated or truncated
    print("saved:", *env.saved_files, sep="\n  ")
