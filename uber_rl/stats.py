"""
stats.py — Statistical significance testing for dissertation results.

Provides:
  - Bootstrap confidence intervals (95% CI on mean reward)
  - Paired t-tests (PPO vs Greedy, PPO vs Random)
  - Effect size (Cohen's d)
  - Full comparison report across all scenarios

Usage:
    python stats.py

    Or import and use programmatically:
        from stats import compare_policies, print_significance_report
"""

import numpy as np
from scipy import stats as scipy_stats
import json
import os

os.makedirs("results/stats", exist_ok=True)


def _json_default(o):
    """Fallback converter for numpy types that json can't serialise natively."""
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------

def bootstrap_ci(data, n_bootstrap=10000, ci=0.95, seed=42):
    """
    Compute bootstrap confidence interval for the mean.
    
    Returns:
        (mean, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(seed)
    data = np.array(data)
    n = len(data)
    
    boot_means = np.array([
        rng.choice(data, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    
    alpha = 1 - ci
    ci_lower = np.percentile(boot_means, 100 * alpha / 2)
    ci_upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    
    return float(np.mean(data)), float(ci_lower), float(ci_upper)


# ---------------------------------------------------------------------------
# Paired t-test
# ---------------------------------------------------------------------------

def paired_ttest(rewards_a, rewards_b):
    """
    Paired t-test between two sets of rewards (same seeds/episodes).
    
    Returns:
        dict with t_statistic, p_value, significant (at 0.05), and direction
    """
    a = np.array(rewards_a)
    b = np.array(rewards_b)
    
    # Paired t-test (two-sided)
    t_stat, p_value = scipy_stats.ttest_rel(a, b)
    
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "significant_001": bool(p_value < 0.01),
        "mean_difference": float(np.mean(a) - np.mean(b)),
        "direction": "A > B" if np.mean(a) > np.mean(b) else "B > A",
    }


# ---------------------------------------------------------------------------
# Welch's t-test (independent samples, unequal variance)
# ---------------------------------------------------------------------------

def welch_ttest(rewards_a, rewards_b):
    """
    Welch's t-test for independent samples with unequal variance.
    Use when episodes are NOT paired (different seeds).
    
    Returns:
        dict with t_statistic, p_value, significant, direction
    """
    a = np.array(rewards_a)
    b = np.array(rewards_b)
    
    t_stat, p_value = scipy_stats.ttest_ind(a, b, equal_var=False)
    
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "significant_001": bool(p_value < 0.01),
        "mean_difference": float(np.mean(a) - np.mean(b)),
        "direction": "A > B" if np.mean(a) > np.mean(b) else "B > A",
    }


# ---------------------------------------------------------------------------
# Cohen's d (effect size)
# ---------------------------------------------------------------------------

def cohens_d(rewards_a, rewards_b):
    """
    Cohen's d effect size between two groups.
    
    Interpretation:
        |d| < 0.2  = negligible
        0.2-0.5    = small
        0.5-0.8    = medium
        > 0.8      = large
    """
    a = np.array(rewards_a)
    b = np.array(rewards_b)
    
    n_a, n_b = len(a), len(b)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    
    if pooled_std == 0:
        return 0.0
    
    d = (a.mean() - b.mean()) / pooled_std
    return float(d)


def interpret_cohens_d(d):
    """Human-readable interpretation of effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


# ---------------------------------------------------------------------------
# Mann-Whitney U test (non-parametric alternative)
# ---------------------------------------------------------------------------

def mann_whitney_test(rewards_a, rewards_b):
    """
    Mann-Whitney U test — non-parametric, no normality assumption.
    Good as a robustness check alongside the t-test.
    """
    a = np.array(rewards_a)
    b = np.array(rewards_b)
    
    u_stat, p_value = scipy_stats.mannwhitneyu(a, b, alternative='two-sided')
    
    return {
        "u_statistic": float(u_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "significant_001": bool(p_value < 0.01),
    }


# ---------------------------------------------------------------------------
# Full comparison between two policies
# ---------------------------------------------------------------------------

def compare_policies(rewards_a, rewards_b, name_a="Policy A", name_b="Policy B",
                     paired=True):
    """
    Run full statistical comparison between two policies.
    
    Args:
        rewards_a: list of episode rewards for policy A
        rewards_b: list of episode rewards for policy B
        name_a: name of policy A
        name_b: name of policy B
        paired: whether episodes are paired (same seeds)
    
    Returns:
        dict with all test results
    """
    mean_a, ci_lower_a, ci_upper_a = bootstrap_ci(rewards_a)
    mean_b, ci_lower_b, ci_upper_b = bootstrap_ci(rewards_b)
    
    if paired and len(rewards_a) == len(rewards_b):
        ttest = paired_ttest(rewards_a, rewards_b)
        test_type = "paired_ttest"
    else:
        ttest = welch_ttest(rewards_a, rewards_b)
        test_type = "welch_ttest"
    
    d = cohens_d(rewards_a, rewards_b)
    mw = mann_whitney_test(rewards_a, rewards_b)
    
    return {
        "policy_a": name_a,
        "policy_b": name_b,
        "n_episodes_a": len(rewards_a),
        "n_episodes_b": len(rewards_b),
        
        # Descriptive stats
        "mean_a": mean_a,
        "std_a": float(np.std(rewards_a)),
        "ci_95_a": (ci_lower_a, ci_upper_a),
        "mean_b": mean_b,
        "std_b": float(np.std(rewards_b)),
        "ci_95_b": (ci_lower_b, ci_upper_b),
        
        # Difference
        "mean_difference": mean_a - mean_b,
        
        # Tests
        "test_type": test_type,
        "ttest": ttest,
        "mann_whitney": mw,
        "cohens_d": d,
        "effect_size_interpretation": interpret_cohens_d(d),
    }


# ---------------------------------------------------------------------------
# Pretty print significance report
# ---------------------------------------------------------------------------

def print_significance_report(comparison: dict):
    """Print a formatted significance report for one comparison."""
    a_name = comparison["policy_a"]
    b_name = comparison["policy_b"]
    
    print(f"\n{'─'*60}")
    print(f"  {a_name} vs {b_name}")
    print(f"{'─'*60}")
    
    ci_a = comparison["ci_95_a"]
    ci_b = comparison["ci_95_b"]
    
    print(f"  {a_name:>10}: {comparison['mean_a']:>8.2f} "
          f"[95% CI: {ci_a[0]:.2f}, {ci_a[1]:.2f}]")
    print(f"  {b_name:>10}: {comparison['mean_b']:>8.2f} "
          f"[95% CI: {ci_b[0]:.2f}, {ci_b[1]:.2f}]")
    print(f"  {'Difference':>10}: {comparison['mean_difference']:>+8.2f}")
    
    ttest = comparison["ttest"]
    print(f"\n  {comparison['test_type']}:")
    print(f"    t = {ttest['t_statistic']:.4f}, p = {ttest['p_value']:.6f}")
    
    if ttest["significant_001"]:
        print(f"    *** Significant at p < 0.01 ***")
    elif ttest["significant_005"]:
        print(f"    **  Significant at p < 0.05 **")
    else:
        print(f"        Not significant (p >= 0.05)")
    
    mw = comparison["mann_whitney"]
    print(f"\n  Mann-Whitney U (non-parametric):")
    print(f"    U = {mw['u_statistic']:.1f}, p = {mw['p_value']:.6f}")
    
    d = comparison["cohens_d"]
    print(f"\n  Effect size: Cohen's d = {d:.3f} ({comparison['effect_size_interpretation']})")
    
    print(f"{'─'*60}")


# ---------------------------------------------------------------------------
# Run full report across all scenarios
# ---------------------------------------------------------------------------

def run_full_report(all_results: dict, all_baselines: dict, all_greedy: dict = None):
    """
    Run significance tests across all scenarios.
    
    Args:
        all_results: {scenario: (histories, eval_summary)} from evaluate.py
        all_baselines: {scenario: {"histories": [...]}} from evaluate.py
        all_greedy: {scenario: {"histories": [...]}} from evaluate.py
    
    Returns:
        dict of all comparisons, also saved to JSON
    """
    all_comparisons = {}
    
    print("\n" + "=" * 60)
    print("  STATISTICAL SIGNIFICANCE REPORT")
    print("=" * 60)
    
    for scenario in all_results:
        print(f"\n{'━'*60}")
        print(f"  SCENARIO: {scenario.upper()}")
        print(f"{'━'*60}")
        
        ppo_rewards = [h["total_reward"] for h in all_results[scenario][0]]
        rnd_rewards = [h["total_reward"] for h in all_baselines[scenario]["histories"]]
        
        # PPO vs Random
        comp_rnd = compare_policies(ppo_rewards, rnd_rewards,
                                     name_a="PPO", name_b="Random",
                                     paired=True)
        print_significance_report(comp_rnd)
        all_comparisons[f"{scenario}_ppo_vs_random"] = comp_rnd
        
        # PPO vs Greedy
        if all_greedy and scenario in all_greedy:
            grd_rewards = [h["total_reward"] for h in all_greedy[scenario]["histories"]]
            comp_grd = compare_policies(ppo_rewards, grd_rewards,
                                         name_a="PPO", name_b="Greedy",
                                         paired=True)
            print_significance_report(comp_grd)
            all_comparisons[f"{scenario}_ppo_vs_greedy"] = comp_grd
    
    # Save to JSON
    # Convert tuples to lists for JSON serialisation
    json_safe = {}
    for key, comp in all_comparisons.items():
        comp_copy = comp.copy()
        comp_copy["ci_95_a"] = list(comp_copy["ci_95_a"])
        comp_copy["ci_95_b"] = list(comp_copy["ci_95_b"])
        json_safe[key] = comp_copy
    
    fpath = "results/stats/significance_report.json"
    with open(fpath, "w") as f:
        json.dump(json_safe, f, indent=2, default=_json_default)
    print(f"\nSaved: {fpath}")
    
    return all_comparisons


# ---------------------------------------------------------------------------
# Standalone runner — loads histories from metrics JSON files
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # This can be run standalone if you have evaluation histories saved,
    # or it's called from evaluate.py after generating results.
    
    # Try to import and run with evaluate.py infrastructure
    try:
        from evaluate import (evaluate_scenario, random_baseline,
                              greedy_baseline)
        import config
        
        scenarios = [
            config.SCENARIO_PEOPLE,
            config.SCENARIO_PARCELS,
            config.SCENARIO_MIXED,
        ]
        
        print("Running statistical significance tests...")
        print("(This evaluates each scenario with 100 episodes per policy)\n")
        
        all_results   = {}
        all_baselines = {}
        all_greedy    = {}
        
        for scenario in scenarios:
            try:
                print(f"\nEvaluating: {scenario}...")
                all_baselines[scenario] = random_baseline(scenario, n_episodes=100)
                all_greedy[scenario] = greedy_baseline(scenario, n_episodes=100)
                histories, eval_summary = evaluate_scenario(scenario, n_episodes=100)
                all_results[scenario] = (histories, eval_summary)
            except ValueError as e:
                print(f"  Skipping {scenario}: {e}")
                continue
        
        if all_results:
            run_full_report(all_results, all_baselines, all_greedy)
        else:
            print("No models found. Train models first, then run stats.")
    
    except ImportError as e:
        print(f"Import error: {e}")
        print("Run this from the uber_rl/ directory, or use as a library.")
