#!/usr/bin/env python3
"""
Quick Demo for Neuro-Symbolic Spacecraft Navigation.

Runs a short simulation to verify the system works correctly.
Uses 50 steps for quick demonstration.
"""

from __future__ import annotations
import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def main():
    """Run a quick demo simulation."""
    print("\n" + "=" * 50)
    print("  NEURO-SYMBOLIC SPACECRAFT - QUICK DEMO")
    print("=" * 50 + "\n")

    from main import load_configs, run_simulation

    try:
        configs = load_configs()
        results = run_simulation(configs, max_steps=50)

        metrics = results["metrics"]

        print("\n" + "=" * 50)
        print("  DEMO COMPLETE")
        print("=" * 50)
        print(f"  Steps:            {metrics.total_steps}")
        print(f"  Success:          {metrics.mission_success}")
        print(f"  Safety Score:     {metrics.safety_compliance_score:.1f}/100")
        print(f"  Total Reward:     {metrics.total_reward:.1f}")
        print(f"  Rejections:       {metrics.total_rejections}")
        print(f"  Interventions:    {metrics.total_interventions}")
        print(f"  Escape Activations: {metrics.escape_activations}")
        print(f"  Path Efficiency:  {metrics.path_efficiency:.4f}")
        print("=" * 50 + "\n")

        return results

    except Exception as e:
        print(f"\n  [ERROR] Demo failed: {e}")
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
