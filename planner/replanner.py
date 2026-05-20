"""
Replanner for Neuro-Symbolic Spacecraft Navigation.

When the verifier rejects an RL-proposed action, the replanner
searches for a safe alternative. It integrates safe action selection
and escape policy to provide robust fallback behavior.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

from environment.physics_engine import PhysicsEngine
from verifier.runtime_verifier import RuntimeVerifier, VerificationResult
from verifier.constraint_engine import ConstraintEngine, ConstraintVerdict
from planner.safe_action_selector import SafeActionSelector
from planner.escape_policy import EscapePolicy


@dataclass
class ReplanResult:
    """Result of the replanning process."""
    original_action: int
    original_action_name: str
    replanned_action: int
    replanned_action_name: str
    verdict: ConstraintVerdict
    escape_activated: bool
    replan_reason: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_action": self.original_action,
            "original_action_name": self.original_action_name,
            "replanned_action": self.replanned_action,
            "replanned_action_name": self.replanned_action_name,
            "escape_activated": self.escape_activated,
            "replan_reason": self.replan_reason,
            "verdict": self.verdict.to_dict()
        }


class Replanner:
    """
    Safe replanning system for rejected actions.
    
    Pipeline:
    1. Verifier rejects RL-proposed action
    2. Replanner queries SafeActionSelector for alternatives
    3. If safe alternatives exist -> select best one
    4. If no safe alternatives -> activate escape policy
    5. Verify replanned action before returning
    
    The replanner ensures that a safe action is ALWAYS available,
    even in highly constrained situations.
    """
    
    def __init__(
        self,
        runtime_verifier: RuntimeVerifier,
        target_position: np.ndarray,
        world_bounds: Optional[np.ndarray] = None,
        escape_duration: int = 5,
        hover_priority: bool = True
    ):
        self.verifier = runtime_verifier
        self.target_position = target_position
        self.hover_priority = hover_priority
        
        # Initialize sub-components
        self.safe_selector = SafeActionSelector(
            constraint_engine=runtime_verifier.constraint_engine,
            target_position=target_position
        )
        
        self.escape_policy = EscapePolicy(
            runtime_verifier=runtime_verifier,
            world_bounds=world_bounds,
            escape_duration=escape_duration
        )
        
        # Statistics
        self.total_replans = 0
        self.successful_replans = 0
        self.escape_activations = 0
    
    def replan(
        self,
        rejected_action_id: int,
        rejected_result: VerificationResult,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None
    ) -> ReplanResult:
        """
        Find a safe alternative to a rejected action.
        
        Args:
            rejected_action_id: The action that was rejected
            rejected_result: Verification result for rejected action
            spacecraft_position: Current spacecraft position
            spacecraft_velocity: Current spacecraft velocity
            debris_positions: Current debris positions
            debris_velocities: Current debris velocities
            position_history: Recent position history
            
        Returns:
            ReplanResult with the safe alternative action
        """
        self.total_replans += 1
        
        # Check if escape mode should be activated
        if rejected_result.escape_mode:
            return self._handle_escape(
                rejected_action_id, rejected_result,
                spacecraft_position, spacecraft_velocity,
                debris_positions, debris_velocities
            )
        
        # Try hover first if configured
        if self.hover_priority:
            hover_result = self._try_hover(
                spacecraft_position, spacecraft_velocity,
                debris_positions, debris_velocities,
                position_history
            )
            if hover_result is not None:
                self.successful_replans += 1
                return hover_result
        
        # Use safe action selector for goal-directed replanning
        safe_action_id, safe_verdict = self.safe_selector.select_safe_action(
            current_position=spacecraft_position,
            current_velocity=spacecraft_velocity,
            debris_positions=debris_positions,
            debris_velocities=debris_velocities,
            position_history=position_history,
            rejection_count=self.verifier._consecutive_rejections
        )
        
        if safe_verdict is not None and safe_verdict.safe:
            self.successful_replans += 1
            return ReplanResult(
                original_action=rejected_action_id,
                original_action_name=PhysicsEngine.get_action_name(rejected_action_id),
                replanned_action=safe_action_id,
                replanned_action_name=PhysicsEngine.get_action_name(safe_action_id),
                verdict=safe_verdict,
                escape_activated=False,
                replan_reason=f"RL action '{PhysicsEngine.get_action_name(rejected_action_id)}' "
                             f"rejected. Safest alternative '{PhysicsEngine.get_action_name(safe_action_id)}' selected."
            )
        
        # Fallback to escape mode
        return self._handle_escape(
            rejected_action_id, rejected_result,
            spacecraft_position, spacecraft_velocity,
            debris_positions, debris_velocities
        )
    
    def _try_hover(
        self,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]],
        position_history: Optional[List[np.ndarray]]
    ) -> Optional[ReplanResult]:
        """Try hover as the first fallback option."""
        hover_verdict = self.verifier.constraint_engine.evaluate_action(
            action_id=0,  # hover
            current_position=spacecraft_position,
            current_velocity=spacecraft_velocity,
            debris_positions=debris_positions,
            debris_velocities=debris_velocities,
            position_history=position_history,
            rejection_count=self.verifier._consecutive_rejections
        )
        
        if hover_verdict.safe:
            return ReplanResult(
                original_action=-1,
                original_action_name="rejected",
                replanned_action=0,
                replanned_action_name="hover",
                verdict=hover_verdict,
                escape_activated=False,
                replan_reason="Emergency hover activated as safe fallback maneuver."
            )
        
        return None
    
    def _handle_escape(
        self,
        rejected_action_id: int,
        rejected_result: VerificationResult,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]]
    ) -> ReplanResult:
        """Handle escape mode activation."""
        if not self.escape_policy.is_active:
            self.escape_policy.activate()
            self.escape_activations += 1
        
        escape_action = self.escape_policy.compute_escape_action(
            current_position=spacecraft_position,
            current_velocity=spacecraft_velocity,
            debris_positions=debris_positions,
            debris_velocities=debris_velocities
        )
        
        # Verify escape action
        escape_verdict = self.verifier.constraint_engine.evaluate_action(
            action_id=escape_action,
            current_position=spacecraft_position,
            current_velocity=spacecraft_velocity,
            debris_positions=debris_positions,
            debris_velocities=debris_velocities
        )
        
        return ReplanResult(
            original_action=rejected_action_id,
            original_action_name=PhysicsEngine.get_action_name(rejected_action_id),
            replanned_action=escape_action,
            replanned_action_name=PhysicsEngine.get_action_name(escape_action),
            verdict=escape_verdict,
            escape_activated=True,
            replan_reason=f"Escape mode activated due to repeated unsafe states. "
                         f"Moving toward safe region via '{PhysicsEngine.get_action_name(escape_action)}'."
        )
    
    def reset(self) -> None:
        """Reset replanner state for new episode."""
        self.escape_policy.deactivate()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return replanner statistics."""
        return {
            "total_replans": self.total_replans,
            "successful_replans": self.successful_replans,
            "escape_activations": self.escape_activations,
            "replan_success_rate": self.successful_replans / max(1, self.total_replans),
            "escape_active": self.escape_policy.is_active
        }
