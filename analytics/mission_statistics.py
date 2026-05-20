"""
Mission Statistics for Neuro-Symbolic Spacecraft Navigation.

Computes statistical summaries and distributions of
mission data for analysis and reporting.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional
from analytics.metrics_engine import MissionMetrics


class MissionStatistics:
    """
    Statistical analysis of mission data.

    Computes descriptive statistics, distributions, and
    trend analysis for mission telemetry data.
    """

    def __init__(self):
        pass

    def compute_summary(self, metrics: MissionMetrics) -> Dict[str, Any]:
        """Compute statistical summary from mission metrics."""
        return {
            "mission_outcome": {
                "success": metrics.mission_success,
                "reason": metrics.mission_failure_reason if not metrics.mission_success else "Target reached",
                "total_steps": metrics.total_steps,
                "target_reached": metrics.target_reached
            },
            "reward_statistics": {
                "total_reward": metrics.total_reward,
                "avg_reward_per_step": metrics.avg_reward_per_step
            },
            "safety_statistics": {
                "safety_compliance_score": metrics.safety_compliance_score,
                "rejection_ratio": metrics.rejection_ratio,
                "intervention_rate": metrics.intervention_rate,
                "collision_avoidance_count": metrics.collision_avoidance_count,
                "min_debris_distance": metrics.min_debris_distance_achieved
            },
            "trajectory_statistics": {
                "path_length": metrics.path_length,
                "path_efficiency": metrics.path_efficiency,
                "avg_velocity": metrics.avg_velocity,
                "max_velocity": metrics.max_velocity
            },
            "verifier_performance": {
                "total_verifications": metrics.total_verifications,
                "total_rejections": metrics.total_rejections,
                "avg_verification_time_ms": metrics.avg_verification_time_ms,
                "max_verification_time_ms": metrics.max_verification_time_ms
            },
            "replanning_statistics": {
                "total_replans": metrics.total_replans,
                "successful_replans": metrics.successful_replans,
                "replan_success_rate": metrics.replan_success_rate,
                "escape_activations": metrics.escape_activations
            }
        }

    def compute_position_statistics(
        self,
        positions: List[np.ndarray]
    ) -> Dict[str, Any]:
        """Compute statistics about spacecraft position distribution."""
        if not positions:
            return {}

        pos_array = np.array(positions)
        return {
            "x_range": [float(np.min(pos_array[:, 0])), float(np.max(pos_array[:, 0]))],
            "y_range": [float(np.min(pos_array[:, 1])), float(np.max(pos_array[:, 1]))],
            "x_mean": float(np.mean(pos_array[:, 0])),
            "y_mean": float(np.mean(pos_array[:, 1])),
            "x_std": float(np.std(pos_array[:, 0])),
            "y_std": float(np.std(pos_array[:, 1]))
        }

    def compute_velocity_statistics(
        self,
        velocities: List[np.ndarray]
    ) -> Dict[str, Any]:
        """Compute statistics about spacecraft velocity distribution."""
        if not velocities:
            return {}

        speeds = [float(np.linalg.norm(v)) for v in velocities]
        return {
            "speed_mean": float(np.mean(speeds)),
            "speed_std": float(np.std(speeds)),
            "speed_min": float(np.min(speeds)),
            "speed_max": float(np.max(speeds)),
            "speed_median": float(np.median(speeds))
        }

    def compute_debris_proximity_distribution(
        self,
        min_distances: List[float],
        safety_radius: float = 1.5
    ) -> Dict[str, Any]:
        """Compute distribution of minimum debris distances."""
        if not min_distances:
            return {}

        distances = np.array(min_distances)
        return {
            "mean_min_distance": float(np.mean(distances)),
            "std_min_distance": float(np.std(distances)),
            "min_min_distance": float(np.min(distances)),
            "max_min_distance": float(np.max(distances)),
            "percent_below_safety_radius": float(np.sum(distances < safety_radius) / len(distances) * 100),
            "safety_radius": safety_radius
        }

    def format_summary_report(self, summary: Dict[str, Any]) -> str:
        """Format statistical summary as readable report."""
        lines = []
        lines.append("=" * 60)
        lines.append("MISSION STATISTICS REPORT")
        lines.append("=" * 60)

        for section_name, section_data in summary.items():
            lines.append(f"\n{section_name.replace('_', ' ').title()}:")
            lines.append("-" * 40)
            for key, value in section_data.items():
                key_display = key.replace('_', ' ').title()
                if isinstance(value, float):
                    lines.append(f"  {key_display}: {value:.4f}")
                elif isinstance(value, list):
                    lines.append(f"  {key_display}: [{', '.join(f'{v:.2f}' for v in value)}]")
                else:
                    lines.append(f"  {key_display}: {value}")

        return "\n".join(lines)
