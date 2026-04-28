import json
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import os

def analyze_convergence(log_dir: str, scenario: str = "mixed"):
    """Load and plot the full learning curve to identify convergence point."""
    
    # find most recent log
    base = log_dir
    candidates = []
    for d in os.listdir(base):
        full = os.path.join(base, d)
        if os.path.isdir(full) and d.startswith(scenario):
            candidates.append((os.path.getmtime(full), full))
    candidates.sort()
    
    results = {}
    for _, log_path in candidates[-5:]:  # last 5 runs
        ea = event_accumulator.EventAccumulator(log_path)
        ea.Reload()
        
        if "rollout/ep_rew_mean" not in ea.Tags().get("scalars", []):
            continue
            
        events = ea.Scalars("rollout/ep_rew_mean")
        steps  = [e.step  for e in events]
        values = [e.value for e in events]
        
        name = os.path.basename(log_path)
        results[name] = (steps, values)
    
    return results

def plot_convergence_with_improvement(results: dict):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Convergence Analysis — Mixed Scenario", fontsize=13)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # Plot 1: raw learning curves
    ax = axes[0]
    for (name, (steps, values)), col in zip(results.items(), colors):
        steps_m = [s/1e6 for s in steps]
        ax.plot(steps_m, values, alpha=0.3, color=col)
        # smoothed
        window = max(1, len(values)//20)
        smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
        ax.plot(steps_m[:len(smoothed)], smoothed, color=col, 
                linewidth=2, label=f"{name} ({steps[-1]/1e6:.0f}M)")
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean reward")
    ax.set_title("Learning curves")
    ax.legend(fontsize=7)

    # Plot 2: improvement per 5M steps window
    ax = axes[1]
    for (name, (steps, values)), col in zip(results.items(), colors):
        window_size = 5_000_000
        improvements = []
        window_centers = []
        
        for i in range(len(steps)-1):
            window_start = steps[i]
            window_end   = window_start + window_size
            
            mask = [j for j, s in enumerate(steps) 
                    if window_start <= s < window_end]
            if len(mask) < 2:
                continue
                
            improvement = values[mask[-1]] - values[mask[0]]
            improvements.append(improvement)
            window_centers.append((window_start + window_size/2) / 1e6)
        
        if improvements:
            ax.plot(window_centers, improvements, color=col, 
                   linewidth=2, label=name, alpha=0.7)
    
    ax.axhline(0, color='black', linewidth=1, linestyle='--', label='No improvement')
    ax.axhline(0.5, color='red', linewidth=1, linestyle=':', 
               label='Convergence threshold (0.5)')
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Reward improvement per 5M steps")
    ax.set_title("Rate of improvement\n(below dashed = converged)")
    ax.legend(fontsize=7)

    # Plot 3: convergence point detection
    ax = axes[2]
    convergence_points = {}
    
    for (name, (steps, values)), col in zip(results.items(), colors):
        # find first point where 5M window improvement < 0.5
        threshold = 0.5
        conv_step = None
        
        window_steps = 5_000_000
        for i in range(len(steps)-1):
            ws = steps[i]
            we = ws + window_steps
            mask = [j for j, s in enumerate(steps) if ws <= s < we]
            if len(mask) < 2:
                continue
            improvement = abs(values[mask[-1]] - values[mask[0]])
            if improvement < threshold:
                conv_step = ws / 1e6
                break
        
        steps_m = [s/1e6 for s in steps]
        window  = max(1, len(values)//20)
        smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
        ax.plot(steps_m[:len(smoothed)], smoothed, color=col, 
                linewidth=2, alpha=0.7)
        
        if conv_step:
            ax.axvline(conv_step, color=col, linestyle='--', alpha=0.5)
            convergence_points[name] = conv_step
    
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean reward (smoothed)")
    ax.set_title("Convergence points\n(dashed lines = converged)")

    plt.tight_layout()
    plt.savefig("results/plots/convergence_analysis.png", dpi=150)
    plt.show()
    print("Saved: results/plots/convergence_analysis.png")
    
    return convergence_points

if __name__ == "__main__":
    import config
    config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
    log_dir = f"logs/tensorboard/{config_tag}"
    
    print(f"Loading logs from: {log_dir}")
    results = analyze_convergence(log_dir)
    
    print(f"\nFound {len(results)} training runs")
    conv_points = plot_convergence_with_improvement(results)
    
    print("\nConvergence points detected:")
    for name, step in conv_points.items():
        print(f"  {name}: ~{step:.0f}M steps")
    
    if conv_points:
        avg_conv = np.mean(list(conv_points.values()))
        print(f"\nRecommended training budget: {avg_conv*1.3:.0f}M steps")
        print(f"(convergence point + 30% buffer)")