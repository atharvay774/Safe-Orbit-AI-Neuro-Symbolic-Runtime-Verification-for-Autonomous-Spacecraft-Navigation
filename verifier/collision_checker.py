"""
Collision Checker for Neuro-Symbolic Spacecraft Navigation.

Provides collision detection and proximity analysis between
the spacecraft and debris objects. Supports both current-state
and predicted-state collision checking.
"""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Any, Optional, Tuple


class CollisionChecker:
    """
    Collision detection engine for runtime safety verification.

    Checks for collisions and near-misses between spacecraft and
    debris objects at current and predicted future positions.
    """

    def __init__(
        self,
        safety_radius: float = 1.5,
        collision_radius: float = 0.3,
        prediction_horizon: int = 5
    ):
        self.safety_radius = safety_radius
        self.collision_radius = collision_radius
        self.prediction_horizon = prediction_horizon

    def check_collision(
        self,
        position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> Tuple[bool, Optional[int], float]:
        """
        Check if a position collides with any debris.

        Args:
            position: Position to check [x, y]
            debris_positions: List of debris positions

        Returns:
            (is_collision, debris_id, min_distance)
            debris_id is the ID of nearest debris if collision, else None
        """
        if not debris_positions:
            return False, None, float('inf')

        distances = []
        for i, dpos in enumerate(debris_positions):
            dist = float(np.linalg.norm(position - dpos))
            distances.append((dist, i))

        distances.sort()
        min_dist = distances[0][0]
        nearest_id = distances[0][1]

        is_collision = min_dist < self.collision_radius
        return is_collision, nearest_id, min_dist

    def check_safety_violation(
        self,
        position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> Tuple[bool, Optional[int], float]:
        """
        Check if a position violates the safety radius around any debris.

        Args:
            position: Position to check [x, y]
            debris_positions: List of debris positions

        Returns:
            (is_unsafe, debris_id, min_distance)
        """
        if not debris_positions:
            return False, None, float('inf')

        distances = []
        for i, dpos in enumerate(debris_positions):
            dist = float(np.linalg.norm(position - dpos))
            distances.append((dist, i))

        distances.sort()
        min_dist = distances[0][0]
        nearest_id = distances[0][1]

        is_unsafe = min_dist < self.safety_radius
        return is_unsafe, nearest_id, min_dist

    def check_predicted_collision(
        self,
        predicted_positions: List[np.ndarray],
        predicted_debris_positions: List[List[np.ndarray]]
    ) -> Tuple[bool, int, int, float]:
        """
        Check for collisions along a predicted trajectory.

        Args:
            predicted_positions: Predicted spacecraft positions at each step
            predicted_debris_positions: Predicted debris positions at each step

        Returns:
            (collision_detected, step, debris_id, min_distance)
        """
        min_dist_overall = float('inf')
        collision_step = -1
        collision_debris_id = -1

        for step_idx, (sc_pos, debris_list) in enumerate(
            zip(predicted_positions, predicted_debris_positions)
        ):
            for debris_idx, dpos in enumerate(debris_list):
                dist = float(np.linalg.norm(sc_pos - dpos))
                if dist < min_dist_overall:
                    min_dist_overall = dist
                    if dist < self.safety_radius:
                        collision_step = step_idx
                        collision_debris_id = debris_idx

        collision_detected = min_dist_overall < self.safety_radius
        return collision_detected, collision_step, collision_debris_id, min_dist_overall

    def compute_risk_score(
        self,
        position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> float:
        """
        Compute a risk score based on proximity to all debris.

        Score is 0.0 (safe, all debris far away) to 1.0 (critical, very close).
        Uses inverse distance weighting.

        Args:
            position: Position to evaluate
            debris_positions: List of debris positions

        Returns:
            Risk score between 0.0 and 1.0
        """
        if not debris_positions:
            return 0.0

        scores = []
        for dpos in debris_positions:
            dist = float(np.linalg.norm(position - dpos))
            if dist < self.collision_radius:
                scores.append(1.0)
            elif dist < self.safety_radius:
                # Linear interpolation from 1.0 (at collision) to 0.0 (at safety radius)
                score = 1.0 - (dist - self.collision_radius) / (self.safety_radius - self.collision_radius)
                scores.append(score)
            else:
                scores.append(0.0)

        # Return the maximum risk (closest debris determines risk level)
        return max(scores)

    def get_debris_risk_map(
        self,
        position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> Dict[int, float]:
        """
        Get risk score for each individual debris object.

        Args:
            position: Spacecraft position
            debris_positions: List of debris positions

        Returns:
            Dict mapping debris_id to risk score
        """
        risk_map = {}
        for i, dpos in enumerate(debris_positions):
            dist = float(np.linalg.norm(position - dpos))
            if dist < self.collision_radius:
                risk_map[i] = 1.0
            elif dist < self.safety_radius:
                risk_map[i] = 1.0 - (dist - self.collision_radius) / (self.safety_radius - self.collision_radius)
            else:
                risk_map[i] = 0.0
        return risk_map
