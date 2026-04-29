import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from stable_baselines3 import PPO
from env.manhattan_env import ManhattanEnv
import config
import os

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
COLORS = {
    "background":  "#F8F8F8",
    "grid":        "#DEDEDE",
    "uber":        "#2C2C2A",
    "passenger":   "#185FA5",
    "pass_dest":   "#85B7EB",
    "locker":      "#0F6E56",
    "dropoff":     "#5DCAA5",
    "delivered":   "#B4B2A9",
    "trail":       "#F0997B",
    "traffic_mod": "#FFE5B4",  # Light Orange for Moderate Traffic
    "traffic_heavy":"#FF9999", # Light Red for Heavy Traffic
}

# ---------------------------------------------------------------------------
# Run one episode with a trained (or random) policy, record history
# ---------------------------------------------------------------------------

def run_episode(scenario: str, use_random: bool = False, seed: int = 42):
    env   = ManhattanEnv(scenario=scenario)
    obs, _ = env.reset(seed=seed)

    if not use_random:
        config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
        model_path = f"models/{scenario}/{config_tag}/final_model"
        model = PPO.load(model_path)

    # record state at each step
    history = []
    history.append(_snapshot(env))

    done          = False
    total_reward  = 0

    while not done:
        if use_random:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done          = terminated or truncated
        history.append(_snapshot(env))

    env.close()
    return history, total_reward

def _snapshot(env: ManhattanEnv) -> dict:
    return {
        "uber":       env.uber_pos.copy(),
        "passengers": [(p.origin.copy(), p.destination.copy(),
                        p.onboard, p.delivered) for p in env.passengers],
        "parcels":    [(par.origin.copy(), par.destination.copy(),
                        par.onboard, par.delivered) for par in env.parcels],
        # Capture the traffic grid for the renderer
        "traffic":    env.traffic_grid.copy() if hasattr(env, 'traffic_grid') else np.ones((env.grid_size, env.grid_size)),
        "step":       env.current_step,
    }

# ---------------------------------------------------------------------------
# Animate one episode
# ---------------------------------------------------------------------------

def animate_episode(scenario: str, use_random: bool = False,
                    seed: int = 42, save: bool = False):

    history, total_reward = run_episode(scenario, use_random=use_random, seed=seed)
    policy_label = "Random policy" if use_random else "PPO policy"

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(COLORS["background"])
    ax.set_facecolor(COLORS["background"])

    gs = config.GRID_SIZE

    def draw_frame(frame_idx):
        ax.clear()
        ax.set_facecolor(COLORS["background"])
        snap = history[frame_idx]

        # --- traffic background ---
        traffic = snap["traffic"]
        for y in range(gs):
            for x in range(gs):
                t_val = traffic[y, x]
                if t_val == 3.0:
                    bg_color = COLORS["traffic_heavy"]
                elif t_val == 2.0:
                    bg_color = COLORS["traffic_mod"]
                else:
                    continue # leave as standard background
                
                # Draw the colored square behind everything else (zorder=0)
                ax.add_patch(plt.Rectangle(
                    (x - 0.5, y - 0.5), 1, 1,
                    facecolor=bg_color, edgecolor='none', zorder=0
                ))

        # --- grid lines ---
        for i in range(gs + 1):
            ax.axhline(i - 0.5, color=COLORS["grid"], linewidth=0.8, zorder=1)
            ax.axvline(i - 0.5, color=COLORS["grid"], linewidth=0.8, zorder=1)

        # --- uber trail (last 5 positions) ---
        trail_start = max(0, frame_idx - 5)
        for t in range(trail_start, frame_idx):
            prev = history[t]["uber"]
            curr = history[t + 1]["uber"]
            alpha = 0.15 + 0.15 * (t - trail_start)
            ax.plot(
                [prev[1], curr[1]],
                [prev[0], curr[0]],
                color=COLORS["trail"],
                linewidth=3,
                alpha=alpha,
                solid_capstyle="round",
                zorder=2
            )

        # --- parcels ---
        for pai, (par_origin, par_dest, onboard, delivered) in enumerate(snap["parcels"]):
            if scenario == config.SCENARIO_PEOPLE:
                continue
            col = COLORS["delivered"] if delivered else COLORS["locker"]
            if not delivered and not onboard:
                ax.add_patch(plt.Rectangle(
                    (par_origin[1] - 0.4, par_origin[0] - 0.4),
                    0.8, 0.8,
                    color=col, zorder=3
                ))
                ax.text(par_origin[1], par_origin[0], f"L{pai+1}",
                        ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white", zorder=4)
            col_d = COLORS["delivered"] if delivered else COLORS["dropoff"]
            ax.add_patch(plt.Rectangle(
                (par_dest[1] - 0.4, par_dest[0] - 0.4),
                0.8, 0.8,
                color=col_d, zorder=3
            ))
            ax.text(par_dest[1], par_dest[0], f"D{pai+1}",
                    ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white", zorder=4)

        # --- passengers ---
        for pi, (p_origin, p_dest, onboard, delivered) in enumerate(snap["passengers"]):
            if scenario == config.SCENARIO_PARCELS:
                continue
            # destination marker always visible until delivered
            col_d = COLORS["delivered"] if delivered else COLORS["pass_dest"]
            ax.add_patch(plt.Circle(
                (p_dest[1], p_dest[0]), 0.38,
                color=col_d, zorder=3
            ))
            ax.text(p_dest[1], p_dest[0], f"X{pi+1}",
                    ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white", zorder=4)
            # origin marker only while waiting
            if not onboard and not delivered:
                ax.add_patch(plt.Circle(
                    (p_origin[1], p_origin[0]), 0.38,
                    color=COLORS["passenger"], zorder=3
                ))
                ax.text(p_origin[1], p_origin[0], f"P{pi+1}",
                    ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="white", zorder=4)

        # --- uber ---
        uber = snap["uber"]
        ax.add_patch(mpatches.RegularPolygon(
            (uber[1], uber[0]), numVertices=6,
            radius=0.42, color=COLORS["uber"], zorder=5
        ))
        ax.text(uber[1], uber[0], "U",
                ha="center", va="center",
                fontsize=10, fontweight="bold",
                color="white", zorder=6)

        # --- axes ---
        ax.set_xlim(-0.5, gs - 0.5)
        ax.set_ylim(gs - 0.5, -0.5)   # flip y so row 0 is at top
        ax.set_xticks(range(gs))
        ax.set_yticks(range(gs))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)

        # --- title & info ---
        pass_on  = any(p[2] for p in snap["passengers"])
        parc_on  = sum(1 for par in snap["parcels"] if par[2])
        pass_del = sum(1 for p in snap["passengers"] if p[3])
        parc_del = sum(1 for par in snap["parcels"] if par[3])

        cargo_str = []
        if pass_on:  cargo_str.append("passenger onboard")
        if parc_on:  cargo_str.append(f"{parc_on} parcel(s) onboard")
        if not cargo_str: cargo_str = ["empty"]

        ax.set_title(
            f"{scenario.upper()} — {policy_label}\n"
            f"Tick {snap['step']}  |  cargo: {', '.join(cargo_str)}\n"
            f"Delivered — passengers: {pass_del}/{config.NUM_PASSENGERS}  "
            f"parcels: {parc_del}/{config.NUM_PARCELS}",
            fontsize=10, loc="left"
        )

        # --- legend ---
        legend_elements = [
            mpatches.Patch(color=COLORS["passenger"], label="P1,P2 = passengers waiting"),
            mpatches.Patch(color=COLORS["pass_dest"], label="X1,X2 = passenger destinations"),
            mpatches.Patch(color=COLORS["locker"],    label="L1,L2 = parcel lockers"),
            mpatches.Patch(color=COLORS["dropoff"],   label="D1,D2 = parcel dropoffs"),
            mpatches.Patch(color=COLORS["traffic_heavy"], label="Heavy Traffic (3 Ticks)"),
            mpatches.Patch(color=COLORS["traffic_mod"],   label="Moderate Traffic (2 Ticks)"),
        ]
        ax.legend(handles=legend_elements, loc="upper right",
                  fontsize=7, framealpha=0.8)

    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=len(history),
        interval=400,       # ms per frame
        repeat=False
    )

    if save:
        fname = f"results/{scenario}_{'random' if use_random else 'ppo'}.gif"
        anim.save(fname, writer="pillow", fps=3)
        print(f"Saved: {fname}")

    plt.tight_layout()
    plt.show()
    return anim



def generate_multiple_episodes(scenario: str, n_episodes: int = 10,
                                use_random: bool = False):
    policy_label = "random" if use_random else "ppo"
    print(f"\nGenerating {n_episodes} episodes for {scenario} ({policy_label})...")

    for seed in range(n_episodes):
        history, total_reward = run_episode(scenario, use_random=use_random, seed=seed)

        # count deliveries in final frame
        final       = history[-1]
        pass_del    = sum(1 for p in final["passengers"] if p[3])
        parc_del    = sum(1 for par in final["parcels"] if par[3])
        steps       = final["step"]

        print(f"  seed {seed:2d} | ticks: {steps:4d} | "
              f"passenger: {pass_del}/{config.NUM_PASSENGERS} | "
              f"parcels: {parc_del}/{config.NUM_PARCELS} | "
              f"reward: {total_reward:.2f}")

        # save gif with seed in filename
        fig, ax = plt.subplots(figsize=(7, 7))
        fig.patch.set_facecolor(COLORS["background"])
        ax.set_facecolor(COLORS["background"])
        gs = config.GRID_SIZE

        def draw_frame(frame_idx, history=history):
            ax.clear()
            ax.set_facecolor(COLORS["background"])
            snap = history[frame_idx]

            # --- traffic background ---
            traffic = snap["traffic"]
            for y in range(gs):
                for x in range(gs):
                    t_val = traffic[y, x]
                    if t_val == 3.0:
                        bg_color = COLORS["traffic_heavy"]
                    elif t_val == 2.0:
                        bg_color = COLORS["traffic_mod"]
                    else:
                        continue 
                    
                    ax.add_patch(plt.Rectangle(
                        (x - 0.5, y - 0.5), 1, 1,
                        facecolor=bg_color, edgecolor='none', zorder=0
                    ))

            for i in range(gs + 1):
                ax.axhline(i - 0.5, color=COLORS["grid"], linewidth=0.8, zorder=1)
                ax.axvline(i - 0.5, color=COLORS["grid"], linewidth=0.8, zorder=1)

            trail_start = max(0, frame_idx - 5)
            for t in range(trail_start, frame_idx):
                prev  = history[t]["uber"]
                curr  = history[t + 1]["uber"]
                alpha = 0.15 + 0.15 * (t - trail_start)
                ax.plot([prev[1], curr[1]], [prev[0], curr[0]],
                        color=COLORS["trail"], linewidth=3,
                        alpha=alpha, solid_capstyle="round", zorder=2)

            for pai, (par_origin, par_dest, onboard, delivered) in enumerate(snap["parcels"]):
                col = COLORS["delivered"] if delivered else COLORS["locker"]
                if not delivered and not onboard:
                    ax.add_patch(plt.Rectangle(
                        (par_origin[1] - 0.4, par_origin[0] - 0.4),
                        0.8, 0.8, color=col, zorder=3))
                    ax.text(par_origin[1], par_origin[0], f"L{pai+1}",
                            ha="center", va="center",
                            fontsize=11, fontweight="bold",
                            color="white", zorder=4)
                col_d = COLORS["delivered"] if delivered else COLORS["dropoff"]
                ax.add_patch(plt.Rectangle(
                    (par_dest[1] - 0.4, par_dest[0] - 0.4),
                    0.8, 0.8, color=col_d, zorder=3))
                ax.text(par_dest[1], par_dest[0], f"D{pai+1}",
                        ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white", zorder=4)

            for pi, (p_origin, p_dest, onboard, delivered) in enumerate(snap["passengers"]):
                col_d = COLORS["delivered"] if delivered else COLORS["pass_dest"]
                ax.add_patch(plt.Circle((p_dest[1], p_dest[0]), 0.38,
                                        color=col_d, zorder=3))
                ax.text(p_dest[1], p_dest[0], f"X{pi+1}",
                        ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white", zorder=4)
                if not onboard and not delivered:
                    ax.add_patch(plt.Circle((p_origin[1], p_origin[0]), 0.38,
                                            color=COLORS["passenger"], zorder=3))
                    ax.text(p_origin[1], p_origin[0], f"P{pi+1}",
                        ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="white", zorder=4)

            uber = snap["uber"]
            ax.add_patch(mpatches.RegularPolygon(
                (uber[1], uber[0]), numVertices=6,
                radius=0.42, color=COLORS["uber"], zorder=5))
            ax.text(uber[1], uber[0], "U",
                    ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white", zorder=6)

            ax.set_xlim(-0.5, gs - 0.5)
            ax.set_ylim(gs - 0.5, -0.5)
            ax.set_xticks(range(gs))
            ax.set_yticks(range(gs))
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.tick_params(length=0)

            pass_on  = any(p[2] for p in snap["passengers"])
            parc_on  = sum(1 for par in snap["parcels"] if par[2])
            pass_del = sum(1 for p in snap["passengers"] if p[3])
            parc_del = sum(1 for par in snap["parcels"] if par[3])
            cargo_str = []
            if pass_on:  cargo_str.append("passenger onboard")
            if parc_on:  cargo_str.append(f"{parc_on} parcel(s) onboard")
            if not cargo_str: cargo_str = ["empty"]

            ax.set_title(
                f"MIXED — PPO | seed {seed}\n"
                f"Tick {snap['step']}  |  cargo: {', '.join(cargo_str)}\n"
                f"Delivered — passengers: {pass_del}/{config.NUM_PASSENGERS}  "
                f"parcels: {parc_del}/{config.NUM_PARCELS}",
                fontsize=10, loc="left"
            )

            legend_elements = [
                mpatches.Patch(color=COLORS["passenger"], label="P1,P2 = passengers waiting"),
                mpatches.Patch(color=COLORS["pass_dest"], label="X1,X2 = passenger destinations"),
                mpatches.Patch(color=COLORS["locker"],    label="L1,L2 = parcel lockers"),
                mpatches.Patch(color=COLORS["dropoff"],   label="D1,D2 = parcel dropoffs"),
                mpatches.Patch(color=COLORS["traffic_heavy"], label="Heavy Traffic (3 Ticks)"),
                mpatches.Patch(color=COLORS["traffic_mod"],   label="Moderate Traffic (2 Ticks)"),
            ]
            ax.legend(handles=legend_elements, loc="upper right",
                      fontsize=7, framealpha=0.8)

        anim = FuncAnimation(fig, draw_frame, frames=len(history),
                             interval=400, repeat=False)

        fname = f"results/{scenario}_{policy_label}_seed{seed}.gif"
        anim.save(fname, writer="pillow", fps=3)
        plt.close(fig)

    print(f"\nAll {n_episodes} episodes saved to results/")
    
# ---------------------------------------------------------------------------
# Main — show all 3 scenarios, PPO vs random side by side
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenarios = [
        #config.SCENARIO_PEOPLE,
        #config.SCENARIO_PARCELS,
        config.SCENARIO_MIXED,
    ]

    print("Controls: close each window to advance to the next scenario.\n")

    for scenario in scenarios:
        print(f"\nShowing: {scenario.upper()} — PPO policy")
        animate_episode(scenario, use_random=False, seed=42, save=True)

        # print(f"Showing: {scenario.upper()} — Random policy")
        # animate_episode(scenario, use_random=True,  seed=42, save=True)

    print("\nAll animations saved to results/")
    
    # generate multiple mixed episodes for analysis
    generate_multiple_episodes(config.SCENARIO_MIXED, n_episodes=10)