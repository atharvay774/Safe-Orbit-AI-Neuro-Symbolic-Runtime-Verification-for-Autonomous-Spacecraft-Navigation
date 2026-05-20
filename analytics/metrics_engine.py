"""
Metrics Engine for Neuro-Symbolic Spacecraft Navigation.

Computes mission-level metrics including safety compliance,
verifier performance, trajectory quality, and overall
mission effectiveness scores.
"""

from __future__ import annotations
import json
import os
import time
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class MissionMetrics:
    """Complete set of mission-level metrics."""
    mission_success: bool
    mission_failure_reason: str
    total_steps: int
    total_reward: float
    avg_reward_per_step: float
    target_reached: bool
    steps_to_target: Optional[int]
    final_distance_to_target: float

    # Verifier metrics
    total_verifications: int
    total_rejections: int
    rejection_ratio: float
    total_interventions: int
    intervention_rate: float
    escape_activations: int

    # Safety metrics
    safety_compliance_score: float  # 0-100
    collision_avoidance_count: int
    min_debris_distance_achieved: float
    boundary_violation_count: int

    # Trajectory metrics
    path_length: float
    path_efficiency: float  # Direct distance / actual path length
    avg_velocity: float
    max_velocity: float

    # Performance metrics
    avg_verification_time_ms: float
    max_verification_time_ms: float
    replan_success_rate: float
    total_replans: int
    successful_replans: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mission_success": self.mission_success,
            "mission_failure_reason": self.mission_failure_reason,
            "total_steps": self.total_steps,
            "total_reward": round(self.total_reward, 2),
            "avg_reward_per_step": round(self.avg_reward_per_step, 3),
            "target_reached": self.target_reached,
            "steps_to_target": self.steps_to_target,
            "final_distance_to_target": round(self.final_distance_to_target, 3),
            "total_verifications": self.total_verifications,
            "total_rejections": self.total_rejections,
            "rejection_ratio": round(self.rejection_ratio, 4),
            "total_interventions": self.total_interventions,
            "intervention_rate": round(self.intervention_rate, 4),
            "escape_activations": self.escape_activations,
            "safety_compliance_score": round(self.safety_compliance_score, 2),
            "collision_avoidance_count": self.collision_avoidance_count,
            "min_debris_distance_achieved": round(self.min_debris_distance_achieved, 3),
            "boundary_violation_count": self.boundary_violation_count,
            "path_length": round(self.path_length, 3),
            "path_efficiency": round(self.path_efficiency, 4),
            "avg_velocity": round(self.avg_velocity, 3),
            "max_velocity": round(self.max_velocity, 3),
            "avg_verification_time_ms": round(self.avg_verification_time_ms, 3),
            "max_verification_time_ms": round(self.max_verification_time_ms, 3),
            "replan_success_rate": round(self.replan_success_rate, 4),
            "total_replans": self.total_replans,
            "successful_replans": self.successful_replans
        }


class MetricsEngine:
    """
    Mission-level metrics computation engine.

    Accumulates data throughout the simulation and computes
    comprehensive metrics at mission end.
    """

    def __init__(self, output_dir: str = "outputs/analytics"):
        self.output_dir = output_dir

        # Accumulators
        self._rewards: List[float] = []
        self._positions: List[np.ndarray] = []
        self._velocities: List[np.ndarray] = []
        self._verification_times: List[float] = []
        self._rejections = 0
        self._verifications = 0
        self._interventions = 0
        self._escape_activations = 0
        self._replans = 0
        self._successful_replans = 0
        self._collision_avoidances = 0
        self._boundary_violations = 0
        self._min_debris_distances: List[float] = []
        self._target_reached = False
        self._steps_to_target: Optional[int] = None

    def record_step(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        reward: float,
        verifier_approved: bool,
        intervention: bool,
        escape_mode: bool,
        replanned: bool,
        replan_success: bool,
        verification_time_ms: float,
        min_debris_distance: float,
        target_reached: bool
    ) -> None:
        """Record metrics for a single step."""
        self._positions.append(position.copy())
        self._velocities.append(velocity.copy())
        self._rewards.append(reward)
        self._verifications += 1
        self._verification_times.append(verification_time_ms)
        self._min_debris_distances.append(min_debris_distance)

        if not verifier_approved:
            self._rejections += 1
        if intervention:
            self._interventions += 1
        if escape_mode:
            self._escape_activations += 1
        if replanned:
            self._replans += 1
        if replan_success:
            self._successful_replans += 1

        if target_reached and not self._target_reached:
            self._target_reached = True
            self._steps_to_target = len(self._positions)

    def compute_metrics(
        self,
        target_position: np.ndarray,
        start_position: np.ndarray
    ) -> MissionMetrics:
        """Compute all mission metrics."""
        total_steps = len(self._positions)
        total_reward = sum(self._rewards)

        # Mission success
        mission_success = self._target_reached
        mission_failure_reason = ""
        if not mission_success:
            if total_steps > 0:
                final_pos = self._positions[-1]
                final_dist = float(np.linalg.norm(final_pos - target_position))
                if self._min_debris_distances and min(self._min_debris_distances) < 0.3:
                    mission_failure_reason = "Collision with debris"
                else:
                    mission_failure_reason = "Maximum steps reached without reaching target"

        # Safety compliance score
        # Higher score = safer mission. Based on: no collisions, few interventions, good debris distance
        safety_score = 100.0
        if self._interventions > 0:
            safety_score -= min(30.0, self._interventions * 1.0)
        if self._min_debris_distances:
            min_dist = min(self._min_debris_distances)
            if min_dist < 0.3:
                safety_score -= 50.0
            elif min_dist < 1.0:
                safety_score -= 20.0
        safety_score = max(0.0, safety_score)

        # Path metrics
        path_length = 0.0
        for i in range(1, len(self._positions)):
            path_length += float(np.linalg.norm(self._positions[i] - self._positions[i - 1]))

        direct_distance = float(np.linalg.norm(target_position - start_position))
        path_efficiency = direct_distance / max(path_length, 0.01)

        # Velocity metrics
        speeds = [float(np.linalg.norm(v)) for v in self._velocities] if self._velocities else [0.0]
        avg_velocity = np.mean(speeds)
        max_velocity = max(speeds)

        # Verification time
        avg_vtime = np.mean(self._verification_times) if self._verification_times else 0.0
        max_vtime = max(self._verification_times) if self._verification_times else 0.0

        # Final distance to target
        final_dist = 0.0
        if self._positions:
            final_dist = float(np.linalg.norm(self._positions[-1] - target_position))

        # Collision avoidance count (interventions that prevented collision)
        collision_avoidances = self._interventions

        return MissionMetrics(
            mission_success=mission_success,
            mission_failure_reason=mission_failure_reason,
            total_steps=total_steps,
            total_reward=total_reward,
            avg_reward_per_step=total_reward / max(total_steps, 1),
            target_reached=self._target_reached,
            steps_to_target=self._steps_to_target,
            final_distance_to_target=final_dist,
            total_verifications=self._verifications,
            total_rejections=self._rejections,
            rejection_ratio=self._rejections / max(self._verifications, 1),
            total_interventions=self._interventions,
            intervention_rate=self._interventions / max(total_steps, 1),
            escape_activations=self._escape_activations,
            safety_compliance_score=safety_score,
            collision_avoidance_count=collision_avoidances,
            min_debris_distance_achieved=min(self._min_debris_distances) if self._min_debris_distances else float('inf'),
            boundary_violation_count=self._boundary_violations,
            path_length=path_length,
            path_efficiency=path_efficiency,
            avg_velocity=avg_velocity,
            max_velocity=max_velocity,
            avg_verification_time_ms=avg_vtime,
            max_verification_time_ms=max_vtime,
            replan_success_rate=self._successful_replans / max(self._replans, 1),
            total_replans=self._replans,
            successful_replans=self._successful_replans
        )

    def save_metrics(self, metrics: MissionMetrics, filename: str = "final_metrics.json") -> str:
        """Save metrics to JSON file."""
        os.makedirs(self.output_dir, exist_ok=True)
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)

        return filepath

    def reset(self) -> None:
        """Reset metrics for new mission."""
        self._rewards = []
        self._positions = []
        self._velocities = []
        self._verification_times = []
        self._rejections = 0
        self._verifications = 0
        self._interventions = 0
        self._escape_activations = 0
        self._replans = 0
        self._successful_replans = 0
        self._collision_avoidances = 0
        self._boundary_violations = 0
        self._min_debris_distances = []
        self._target_reached = False
        self._steps_to_target = None
