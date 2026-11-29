"""Regenerate docs/images/large-bridge-layers.png, the layered heatmap of a bridge with 806 elements shown in the
README: a viaduct with 100 spans, four girder lines and guardrails on both sides.

Usage (from the repository root):
    python docs/make_large_bridge_figure.py
"""
import os

from InfrastructuresPlanner.envs import InfraParameters, InfraPlannerEnv, RecordBridgeHealth

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", "large-bridge-layers.png")
SPANS = 100
LAYOUT = {
    "Beams": [(f"BM-S{s + 1:03d}-G{g + 1}", s / SPANS, (s + 1) / SPANS, g) for g in range(4) for s in range(SPANS)],
    "Guardrail": [(f"GR-{side}{s + 1:03d}", s / SPANS, (s + 1) / SPANS, lane)
                  for lane, side in enumerate("LR") for s in range(SPANS)],
}
NETWORK = [[400, 2, 100, 200, 4, 100]]     # Beams, Front Wall, Slabs, Guardrail, Wing Wall, Pavement
YEAR = 60

if __name__ == "__main__":
    params = InfraParameters(network=NETWORK, element_layout=LAYOUT)
    env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, total_years=YEAR, params=params))   # built-in expert
    obs, _ = env.reset(seed=1)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.unwrapped.expert_action(obs))
        done = terminated or truncated
    env.plot_layers(bridge=0, year=YEAR).savefig(OUT, dpi=100)
    print("saved", OUT)
