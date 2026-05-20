"""
Runtime Verifier for Neuro-Symbolic Spacecraft Navigation.

The central verification orchestrator that inspects every action
before execution. This is the HEART of the neuro-symbolic architecture:
the symbolic component that has final authority over all actions.

Pipeline:
1. RL Agent proposes action
2. RuntimeVerifier predicts next state
3. Evaluates all safety constraints
4. Rejects unsafe actions
5. Triggers replanning if needed
6. Activates emergency modes if necessary
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import time

from verifier.collision_checker import CollisionChecker
from verifier.safety_rules import SafetyRules, RuleViolation, RuleSeverity
from verifier.constraint_engine import ConstraintEngine, ConstraintVerdict
from verifier.trap_detector import TrapDetector, TrapDetection
from environment.physics_engine import PhysicsEngine


@dataclass
class VerificationResult:
    """Complete result of action verification."""
    action_id: int
    action_name: str
    approved: bool
    verdict: ConstraintVerdict
    trap_detection: TrapDetection
    intervention: bool
    emergency_mode: bool
    escape_mode: bool
    verification_time_ms: float
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_name": self.action_name,
            "approved": self.approved,
            "intervention": self.intervention,
            "emergency_mode": self.emergency_mode,
            "escape_mode": self.escape_mode,
            "verification_time_ms": self.verification_time_ms,
            "reasoning": self.reasoning,
            "verdict": self.verdict.to_dict(),
            "trap_detection": self.trap_detection.to_dict()
        }


class RuntimeVerifier:
    """
    Symbolic Runtime Verifier with final authority over all actions.

    This module embodies the symbolic component of the neuro-symbolic
    architecture. It provides:
    - Pre-execution action verification
    - Multi-step trajectory prediction
    - Safety constraint evaluation
    - Trap and deadlock detection
    - Emergency mode activation
    - Human-readable safety reasoning

    The verifier ALWAYS has final authority. The RL agent can propose
    actions, but the verifier decides whether they are safe to execute.
    """

    def __init__(
        self,
        safety_radius: float = 1.5,
        max_speed: float = 2.0,
        max_acceleration: float = 1.5,
        boundary_margin: float = 0.5,
        world_bounds: Optional[np.ndarray] = None,
        prediction_horizon: int = 5,
        physics_engine: Optional[PhysicsEngine] = None,
        escape_rejection_limit: int = 5,
        verbose: bool = True
    ):
        self.world_bounds = world_bounds if world_bounds is not None else np.array([10.0, 10.0])
        self.prediction_horizon = prediction_horizon
        self.escape_rejection_limit = escape_rejection_limit
        self.verbose = verbose

        # Physics engine for predictions
        self.physics = physics_engine or PhysicsEngine(
            world_width=self.world_bounds[0],
            world_height=self.world_bounds[1],
            max_speed=max_speed
        )

        # Sub-modules
        self.constraint_engine = ConstraintEngine(
            safety_radius=safety_radius,
            max_speed=max_speed,
            max_acceleration=max_acceleration,
            boundary_margin=boundary_margin,
            world_bounds=self.world_bounds,
            prediction_horizon=prediction_horizon,
            physics_engine=self.physics
        )

        self.trap_detector = TrapDetector(
            rejection_threshold=escape_rejection_limit
        )

        # Statistics
        self.total_verifications = 0
        self.total_rejections = 0
        self.total_interventions = 0
        self.escape_mode_active = False
        self._consecutive_rejections = 0

    def verify_action(
        self,
        action_id: int,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None
    ) -> VerificationResult:
        """
        Verify whether an action is safe to execute.

        This is the MAIN entry point for runtime verification.
        Every action proposed by the RL agent must pass through
        this method before execution.

        Args:
            action_id: Proposed action ID from RL agent
            spacecraft_position: Current spacecraft position
            spacecraft_velocity: Current spacecraft velocity
            debris_positions: Current debris positions
            debris_velocities: Current debris velocities
            position_history: Recent position history

        Returns:
            VerificationResult with complete safety assessment
        """
        start_time = time.perf_counter()

        self.total_verifications += 1

        # Evaluate constraints
        verdict = self.constraint_engine.evaluate_action(
            action_id=action_id,
            current_position=spacecraft_position,
            current_velocity=spacecraft_velocity,
            debris_positions=debris_positions,
            debris_velocities=debris_velocities,
            position_history=position_history,
            rejection_count=self._consecutive_rejections
        )

        # Update trap detector
        self.trap_detector.update(spacecraft_position, was_rejected=not verdict.safe)
        trap_result = self.trap_detector.detect()

        # Track consecutive rejections
        if verdict.safe:
            self._consecutive_rejections = 0
        else:
            self._consecutive_rejections += 1
            self.total_rejections += 1

        # Determine intervention and emergency status
        intervention = not verdict.safe
        emergency_mode = trap_result.is_trapped and trap_result.trap_type == "rejection_loop"
        escape_mode = trap_result.is_trapped

        if escape_mode:
            self.escape_mode_active = True
            self.total_interventions += 1

        # Build reasoning
        reasoning = self._build_reasoning(verdict, trap_result)

        # Compute verification time
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        result = VerificationResult(
            action_id=action_id,
            action_name=PhysicsEngine.get_action_name(action_id),
            approved=verdict.safe and not (escape_mode and self._consecutive_rejections >= self.escape_rejection_limit),
            verdict=verdict,
            trap_detection=trap_result,
            intervention=intervention,
            emergency_mode=emergency_mode,
            escape_mode=escape_mode,
            verification_time_ms=elapsed_ms,
            reasoning=reasoning
        )

        if self.verbose and intervention:
            self._print_rejection(result)

        return result

    def verify_and_predict(
        self,
        action_id: int,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None
    ) -> Tuple[VerificationResult, np.ndarray, np.ndarray]:
        """
        Verify action AND return predicted next state.

        Returns:
            (verification_result, predicted_position, predicted_velocity)
        """
        result = self.verify_action(
            action_id, spacecraft_position, spacecraft_velocity,
            debris_positions, debris_velocities, position_history
        )

        predicted_pos, predicted_vel = self.physics.predict_state(
            spacecraft_position, spacecraft_velocity, action_id
        )

        return result, predicted_pos, predicted_vel

    def find_safe_alternatives(
        self,
        spacecraft_position: np.ndarray,
        spacecraft_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None,
        position_history: Optional[List[np.ndarray]] = None
    ) -> List[Tuple[int, ConstraintVerdict]]:
        """
        Find all safe alternative actions from current state.

        Returns list of (action_id, verdict) tuples sorted by
        safety score (safest first).
        """
        return self.constraint_engine.find_safe_actions(
            spacecraft_position, spacecraft_velocity,
            debris_positions, debris_velocities,
            position_history, self._consecutive_rejections
        )

    def _build_reasoning(
        self,
        verdict: ConstraintVerdict,
        trap: TrapDetection
    ) -> str:
        """Build human-readable reasoning string."""
        parts = []

        if verdict.safe:
            parts.append(f"Action '{verdict.action_name}' APPROVED.")
            parts.append("All safety constraints satisfied.")
        else:
            violated = [v for v in verdict.violations if v.violated]
            parts.append(f"Action '{verdict.action_name}' REJECTED.")
            for v in violated:
                parts.append(v.message)

        if trap.is_trapped:
            parts.append(f"TRAP DETECTED: {trap.details.get('message', trap.trap_type)}.")
            if trap.trap_type == "rejection_loop":
                parts.append("Escape mode activated due to repeated unsafe states.")

        return " ".join(parts)

    def _print_rejection(self, result: VerificationResult) -> None:
        """Print rejection details to console."""
        print(f"\n  ⚠ VERIFIER REJECTION: {result.action_name}")
        print(f"    Reason: {result.reasoning}")
        if result.escape_mode:
            print(f"    🔴 ESCAPE MODE ACTIVATED")

    def reset(self) -> None:
        """Reset verifier state for new episode."""
        self.trap_detector.reset()
        self._consecutive_rejections = 0
        self.escape_mode_active = False

    def get_statistics(self) -> Dict[str, Any]:
        """Return verifier statistics."""
        return {
            "total_verifications": self.total_verifications,
            "total_rejections": self.total_rejections,
            "total_interventions": self.total_interventions,
            "rejection_ratio": self.total_rejections / max(1, self.total_verifications),
            "escape_mode_active": self.escape_mode_active,
            "consecutive_rejections": self._consecutive_rejections
        }
