"""
Safe Action Selector for Neuro-Symbolic Spacecraft Navigation.

Selects the best safe action from available alternatives,
using risk scoring and goal-directed heuristics.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from environment.physics_engine import PhysicsEngine
from verifier.constraint_engine import ConstraintEngine, ConstraintVerdict


class SafeActionSelector:
    """
    Selects the safest action that also makes progress toward the target.
    
    Strategy:
    1. Get all safe actions from constraint engine
    2. Rank by combined safety + progress score
    3. Return the best action
    
    This balances safety (primary) with goal-directed behavior (secondary).
    """
    
    def __init__(
        self,
        constraint_engine: ConstraintEngine,
        target_position: np.ndarray,
        safety_weight: float = 0.7,
        progress_weight: float = 0.3
    ):
        self.constraint_engine = constraint_engine
        self.target_position = target_position
        self.safety_weight = safety_weight
        self.progress_weight = progress_weight
    
    def select_safe_action(
        self,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> Tuple[int, Optional[ConstraintVerdict]]:
        """
        Select the best safe action from current state.
        
        Returns:
            (action_id, verdict) or (0, None) if no safe action found
        """
        safe_actions = self.constraint_engine.find_safe_actions(
            current_position, current_velocity,
            debris_positions, debris_velocities,
            position_history, rejection_count
        )
        
        if not safe_actions:
            # No safe actions found — hover as last resort
            hover_verdict = self.constraint_engine.evaluate_action(
                action_id=0,  # hover
                current_position=current_position,
                current_velocity=current_velocity,
                debris_positions=debris_positions,
                debris_velocities=debris_velocities,
                position_history=position_history,
                rejection_count=rejection_count
            )
            return 0, hover_verdict
        
        # Score each safe action by progress toward target
        scored_actions = []
        for action_id, verdict in safe_actions:
            progress_score = self._compute_progress_score(
                verdict.predicted_position, verdict.predicted_velocity
            )
            combined_score = (
                self.safety_weight * (1.0 - verdict.risk_score) +
                self.progress_weight * progress_score
            )
            scored_actions.append((action_id, verdict, combined_score))
        
        # Sort by combined score (highest first)
        scored_actions.sort(key=lambda x: x[2], reverse=True)
        
        best_action_id = scored_actions[0][0]
        best_verdict = scored_actions[0][1]
        
        return best_action_id, best_verdict
    
    def _compute_progress_score(
        self,
        predicted_position: np.ndarray,
        predicted_velocity: np.ndarray
    ) -> float:
        """
        Compute how much an action progresses toward the target.
        
        Score is between 0.0 and 1.0 where 1.0 means the action
        would place the spacecraft exactly at the target.
        """
        distance = float(np.linalg.norm(predicted_position - self.target_position))
        # Normalize by max possible distance (diagonal of world)
        max_distance = float(np.linalg.norm(
            np.array([10.0, 10.0]) - np.array([0.0, 0.0])
        ))
        progress = 1.0 - (distance / max_distance)
        return max(0.0, min(1.0, progress))
    
    def get_ranked_safe_actions(
        self,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> List[Tuple[int, ConstraintVerdict, float]]:
        """
        Get all safe actions ranked by combined safety+progress score.
        
        Returns:
            List of (action_id, verdict, score) tuples, sorted by score descending
        """
        safe_actions = self.constraint_engine.find_safe_actions(
            current_position, current_velocity,
            debris_positions, debris_velocities,
            position_history, rejection_count
        )
        
        ranked = []
        for action_id, verdict in safe_actions:
            progress_score = self._compute_progress_score(
                verdict.predicted_position, verdict.predicted_velocity
            )
            combined_score = (
                self.safety_weight * (1.0 - verdict.risk_score) +
                self.progress_weight * progress_score
            )
            ranked.append((action_id, verdict, combined_score))
        
        ranked.sort(key=lambda x: x[2], reverse=True)
        return ranked
