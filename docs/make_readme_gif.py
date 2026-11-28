"""Regenerate docs/images/bridge-layers.gif, the layered health heatmap shown in the README.

Usage (from the repository root):
    python docs/make_readme_gif.py
"""
import os

from InfrastructuresPlanner.envs import InfraPlannerEnv, RecordBridgeHealth

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", "bridge-layers.gif")

if __name__ == "__main__":
    env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2))      # bridge level, built-in expert
    obs, _ = env.reset(seed=3)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.unwrapped.expert_action(obs))
        done = terminated or truncated
    env.animate_layers(bridge=0, save_path=OUT, fps=8, dpi=80)
    print("saved", OUT)
