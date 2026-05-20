"""
Constraint Engine for Neuro-Symbolic Spacecraft Navigation.

Orchestrates all safety constraint checks and produces a unified
verdict on whether an action is safe to execute. Integrates
collision checking, safety rules, and prediction.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

from verifier.collision_checker import CollisionChecker
from verifier.safety_rules import SafetyRules, RuleViolation, RuleSeverity
from environment.physics_engine import PhysicsEngine


@dataclass
class ConstraintVerdict:
    """Unified verdict from the constraint engine."""
    safe: bool
    action_id: int
    action_name: str
    violations: List[RuleViolation]
    risk_score: float
    predicted_position: np.ndarray
    predicted_velocity: np.ndarray
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "safe": self.safe,
            "action_id": self.action_id,
            "action_name": self.action_name,
            "violations": [v.to_dict() for v in self.violations],
            "risk_score": self.risk_score,
            "predicted_position": self.predicted_position.tolist(),
            "predicted_velocity": self.predicted_velocity.tolist(),
            "reason": self.reason
        }


class ConstraintEngine:
    """
    Unified constraint evaluation engine.

    Combines collision checking, safety rule evaluation, and
    trajectory prediction to produce a single safety verdict
    for any proposed action.
    """

    def __init__(
        self,
        safety_radius: float = 1.5,
        max_speed: float = 2.0,
        max_acceleration: float = 1.5,
        boundary_margin: float = 0.5,
        world_bounds: Optional[np.ndarray] = None,
        prediction_horizon: int = 5,
        physics_engine: Optional[PhysicsEngine] = None
    ):
        self.world_bounds = world_bounds if world_bounds is not None else np.array([10.0, 10.0])
        self.prediction_horizon = prediction_horizon
        self.physics = physics_engine or PhysicsEngine(
            world_width=self.world_bounds[0],
            world_height=self.world_bounds[1],
            max_speed=max_speed
        )

        self.collision_checker = CollisionChecker(
            safety_radius=safety_radius,
            prediction_horizon=prediction_horizon
        )

        self.safety_rules = SafetyRules(
            safety_radius=safety_radius,
            max_speed=max_speed,
            max_acceleration=max_acceleration,
            boundary_margin=boundary_margin,
            world_bounds=self.world_bounds
        )

    def evaluate_action(
        self,
        action_id: int,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> ConstraintVerdict:
        """
        Evaluate whether an action is safe to execute.

        This is the main entry point for the constraint engine.
        It predicts the next state, evaluates all safety rules,
        and produces a unified verdict.

        Args:
            action_id: Proposed action ID
            current_position: Current spacecraft position
            current_velocity: Current spacecraft velocity
            debris_positions: Current debris positions
            debris_velocities: Current debris velocities (for prediction)
            position_history: Recent position history
            rejection_count: Consecutive rejection count

        Returns:
            ConstraintVerdict with safety assessment
        """
        # Predict next state
        predicted_pos, predicted_vel = self.physics.predict_state(
            current_position, current_velocity, action_id
        )

        # Evaluate all safety rules
        violations = self.safety_rules.evaluate_all(
            predicted_position=predicted_pos,
            predicted_velocity=predicted_vel,
            current_velocity=current_velocity,
            action_id=action_id,
            debris_positions=debris_positions,
            position_history=position_history,
            rejection_count=rejection_count
        )

        # Compute risk score
        risk_score = self.collision_checker.compute_risk_score(predicted_pos, debris_positions)

        # Predictive verification: check future trajectory
        if debris_velocities and self.prediction_horizon > 1:
            pred_violation = self._predictive_check(
                predicted_pos, predicted_vel,
                debris_positions, debris_velocities
            )
            if pred_violation is not None:
                violations.append(pred_violation)

        # Determine overall safety
        has_violation = self.safety_rules.has_critical_violation(violations)
        violated_rules = self.safety_rules.get_violated_rules(violations)

        # Build reason string
        if not has_violation and not violated_rules:
            reason = f"Action '{PhysicsEngine.get_action_name(action_id)}' approved - all safety constraints satisfied."
        else:
            reasons = [v.message for v in violated_rules if v.violated]
            reason = " | ".join(reasons) if reasons else "Action rejected due to safety constraints."

        return ConstraintVerdict(
            safe=not has_violation,
            action_id=action_id,
            action_name=PhysicsEngine.get_action_name(action_id),
            violations=violations,
            risk_score=risk_score,
            predicted_position=predicted_pos,
            predicted_velocity=predicted_vel,
            reason=reason
        )

    def _predictive_check(
        self,
        start_position: np.ndarray,
        start_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: List[np.ndarray]
    ) -> Optional[RuleViolation]:
        """
        Perform multi-step predictive verification.

        Predicts the trajectory if the spacecraft continues with
        current velocity and checks for future collisions.
        """
        # Predict spacecraft trajectory (assuming no further thrust)
        sc_trajectory = [start_position.copy()]
        curr_pos = start_position.copy()
        curr_vel = start_velocity.copy()

        for _ in range(self.prediction_horizon - 1):
            curr_pos = curr_pos + curr_vel * self.physics.dt
            sc_trajectory.append(curr_pos.copy())

        # Predict debris positions
        debris_predictions = self.physics.predict_debris_positions(
            debris_positions, debris_velocities, self.prediction_horizon - 1
        )

        # Check for future collisions
        collision_detected, step, debris_id, min_dist = \
            self.collision_checker.check_predicted_collision(
                sc_trajectory, debris_predictions
            )

        if collision_detected:
            return RuleViolation(
                rule_name="predictive_collision",
                violated=True,
                severity=RuleSeverity.WARNING,
                message=f"Predictive warning: collision risk with debris {debris_id} "
                        f"in {step+1} steps (distance={min_dist:.2f}).",
                details={
                    "predicted_step": step + 1,
                    "debris_id": debris_id,
                    "min_distance": min_dist,
                    "safety_radius": self.collision_checker.safety_radius
                }
            )

        return None

    def batch_evaluate(
        self,
        action_ids: List[int],
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> List[ConstraintVerdict]:
        """Evaluate multiple actions and return verdicts for each."""
        return [
            self.evaluate_action(
                aid, current_position, current_velocity,
                debris_positions, debris_velocities,
                position_history, rejection_count
            )
            for aid in action_ids
        ]

    def find_safe_actions(
        self,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> List[Tuple[int, ConstraintVerdict]]:
        """
        Find all safe actions from current state.

        Returns:
            List of (action_id, verdict) tuples for safe actions,
            sorted by risk score (lowest risk first).
        """
        all_ids = PhysicsEngine.get_all_action_ids()
        verdicts = self.batch_evaluate(
            all_ids, current_position, current_velocity,
            debris_positions, debris_velocities,
            position_history, rejection_count
        )

        safe_actions = [
            (v.action_id, v) for v in verdicts if v.safe
        ]

        # Sort by risk score (safest first)
        safe_actions.sort(key=lambda x: x[1].risk_score)

        return safe_actions
