"""
Safety Rules Engine for Neuro-Symbolic Spacecraft Navigation.

Defines the symbolic safety rules that govern spacecraft behavior.
Each rule is a discrete, inspectable, explainable constraint that
can reject unsafe actions and trigger fallback behaviors.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from enum import Enum


class RuleSeverity(Enum):
    """Severity level of safety rule violations."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


@dataclass
class RuleViolation:
    """Result of a safety rule evaluation."""
    rule_name: str
    violated: bool
    severity: RuleSeverity
    message: str
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "violated": self.violated,
            "severity": self.severity.value,
            "message": self.message,
            "details": self.details
        }


class SafetyRules:
    """
    Symbolic Safety Rules Engine.

    Each rule is implemented as a discrete method that evaluates
    a predicted state and returns whether the rule is violated.
    Rules are the core symbolic component of the neuro-symbolic
    architecture.
    """

    def __init__(
        self,
        safety_radius: float = 1.5,
        max_speed: float = 2.0,
        max_acceleration: float = 1.5,
        boundary_margin: float = 0.5,
        world_bounds: Optional[np.ndarray] = None
    ):
        self.safety_radius = safety_radius
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.boundary_margin = boundary_margin
        self.world_bounds = world_bounds if world_bounds is not None else np.array([10.0, 10.0])

        # Rule registry
        self._rules = {
            "collision_check": self._check_collision,
            "velocity_check": self._check_velocity,
            "acceleration_check": self._check_acceleration,
            "boundary_check": self._check_boundary,
            "momentum_check": self._check_momentum,
            "trap_check": self._check_trap,
        }

    def evaluate_all(
        self,
        predicted_position: np.ndarray,
        predicted_velocity: np.ndarray,
        current_velocity: np.ndarray,
        action_id: int,
        debris_positions: List[np.ndarray],
        position_history: Optional[List[np.ndarray]] = None,
        rejection_count: int = 0
    ) -> List[RuleViolation]:
        """
        Evaluate all safety rules against a predicted state.

        Args:
            predicted_position: Predicted position after action
            predicted_velocity: Predicted velocity after action
            current_velocity: Current velocity before action
            action_id: Proposed action ID
            debris_positions: Current debris positions
            position_history: Recent position history (for trap detection)
            rejection_count: Number of consecutive rejections

        Returns:
            List of RuleViolation objects
        """
        context = {
            "predicted_position": predicted_position,
            "predicted_velocity": predicted_velocity,
            "current_velocity": current_velocity,
            "action_id": action_id,
            "debris_positions": debris_positions,
            "position_history": position_history or [],
            "rejection_count": rejection_count
        }

        violations = []
        for rule_name, rule_func in self._rules.items():
            violation = rule_func(context)
            violations.append(violation)

        return violations

    def evaluate_critical(
        self,
        predicted_position: np.ndarray,
        predicted_velocity: np.ndarray,
        current_velocity: np.ndarray,
        action_id: int,
        debris_positions: List[np.ndarray]
    ) -> List[RuleViolation]:
        """Evaluate only critical safety rules (fast path)."""
        context = {
            "predicted_position": predicted_position,
            "predicted_velocity": predicted_velocity,
            "current_velocity": current_velocity,
            "action_id": action_id,
            "debris_positions": debris_positions,
            "position_history": [],
            "rejection_count": 0
        }

        return [
            self._check_collision(context),
            self._check_velocity(context),
            self._check_boundary(context),
        ]

    def has_critical_violation(self, violations: List[RuleViolation]) -> bool:
        """Check if any violation is critical or emergency severity."""
        return any(
            v.violated and v.severity in (RuleSeverity.CRITICAL, RuleSeverity.EMERGENCY)
            for v in violations
        )

    def has_any_violation(self, violations: List[RuleViolation]) -> bool:
        """Check if any rule is violated."""
        return any(v.violated for v in violations)

    def get_violated_rules(self, violations: List[RuleViolation]) -> List[RuleViolation]:
        """Return only violated rules."""
        return [v for v in violations if v.violated]

    def _check_collision(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Reject action if predicted position violates safety radius around debris."""
        pred_pos = ctx["predicted_position"]
        debris_positions = ctx["debris_positions"]
        action_id = ctx["action_id"]

        if not debris_positions:
            return RuleViolation(
                rule_name="collision_check",
                violated=False,
                severity=RuleSeverity.INFO,
                message="No debris objects in environment.",
                details={"min_distance": float('inf')}
            )

        distances = [float(np.linalg.norm(pred_pos - dpos)) for dpos in debris_positions]
        min_dist = min(distances)
        nearest_idx = distances.index(min_dist)

        if min_dist < self.safety_radius:
            return RuleViolation(
                rule_name="collision_check",
                violated=True,
                severity=RuleSeverity.CRITICAL,
                message=f"Unsafe action: predicted position violates safety radius "
                        f"around debris object {nearest_idx} (distance={min_dist:.2f} < {self.safety_radius:.2f}).",
                details={
                    "min_distance": min_dist,
                    "safety_radius": self.safety_radius,
                    "nearest_debris_id": nearest_idx,
                    "action_id": action_id
                }
            )

        return RuleViolation(
            rule_name="collision_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message=f"Collision check passed (min distance={min_dist:.2f}).",
            details={"min_distance": min_dist}
        )

    def _check_velocity(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Reject action if predicted velocity exceeds maximum speed."""
        pred_vel = ctx["predicted_velocity"]
        speed = float(np.linalg.norm(pred_vel))

        if speed > self.max_speed:
            return RuleViolation(
                rule_name="velocity_check",
                violated=True,
                severity=RuleSeverity.CRITICAL,
                message=f"Rejected because predicted velocity ({speed:.2f}) exceeds "
                        f"safety threshold ({self.max_speed:.2f}).",
                details={
                    "predicted_speed": speed,
                    "max_speed": self.max_speed,
                    "predicted_velocity": pred_vel.tolist()
                }
            )

        return RuleViolation(
            rule_name="velocity_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message=f"Velocity check passed (speed={speed:.2f}).",
            details={"predicted_speed": speed}
        )

    def _check_acceleration(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Reject action if acceleration exceeds maximum limit."""
        current_vel = ctx["current_velocity"]
        pred_vel = ctx["predicted_velocity"]
        action_id = ctx["action_id"]

        # Approximate acceleration as velocity change
        delta_v = pred_vel - current_vel
        accel_mag = float(np.linalg.norm(delta_v))

        if accel_mag > self.max_acceleration:
            return RuleViolation(
                rule_name="acceleration_check",
                violated=True,
                severity=RuleSeverity.WARNING,
                message=f"Acceleration ({accel_mag:.2f}) exceeds limit ({self.max_acceleration:.2f}).",
                details={
                    "acceleration_magnitude": accel_mag,
                    "max_acceleration": self.max_acceleration,
                    "action_id": action_id
                }
            )

        return RuleViolation(
            rule_name="acceleration_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message=f"Acceleration check passed (magnitude={accel_mag:.2f}).",
            details={"acceleration_magnitude": accel_mag}
        )

    def _check_boundary(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Reject action if predicted position is outside world bounds with margin."""
        pred_pos = ctx["predicted_position"]

        outside = False
        violations = []

        if pred_pos[0] < self.boundary_margin:
            outside = True
            violations.append(f"x={pred_pos[0]:.2f} < margin={self.boundary_margin}")
        elif pred_pos[0] > self.world_bounds[0] - self.boundary_margin:
            outside = True
            violations.append(f"x={pred_pos[0]:.2f} > {self.world_bounds[0] - self.boundary_margin:.2f}")

        if pred_pos[1] < self.boundary_margin:
            outside = True
            violations.append(f"y={pred_pos[1]:.2f} < margin={self.boundary_margin}")
        elif pred_pos[1] > self.world_bounds[1] - self.boundary_margin:
            outside = True
            violations.append(f"y={pred_pos[1]:.2f} > {self.world_bounds[1] - self.boundary_margin:.2f}")

        if outside:
            return RuleViolation(
                rule_name="boundary_check",
                violated=True,
                severity=RuleSeverity.CRITICAL,
                message=f"Emergency hover activated because next trajectory exits world bounds "
                        f"({'; '.join(violations)}).",
                details={
                    "predicted_position": pred_pos.tolist(),
                    "world_bounds": self.world_bounds.tolist(),
                    "margin": self.boundary_margin,
                    "violations": violations
                }
            )

        return RuleViolation(
            rule_name="boundary_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message=f"Boundary check passed (position within bounds with margin).",
            details={"predicted_position": pred_pos.tolist()}
        )

    def _check_momentum(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Reject action if spacecraft has dangerous momentum toward boundary."""
        pred_pos = ctx["predicted_position"]
        pred_vel = ctx["predicted_velocity"]

        # Check if moving toward boundary AND close to boundary
        dangerous = False
        reasons = []

        # Check X boundaries
        if pred_pos[0] < self.boundary_margin * 2 and pred_vel[0] < 0:
            dangerous = True
            reasons.append(f"moving toward left boundary (x={pred_pos[0]:.2f}, vx={pred_vel[0]:.2f})")
        elif pred_pos[0] > self.world_bounds[0] - self.boundary_margin * 2 and pred_vel[0] > 0:
            dangerous = True
            reasons.append(f"moving toward right boundary (x={pred_pos[0]:.2f}, vx={pred_vel[0]:.2f})")

        # Check Y boundaries
        if pred_pos[1] < self.boundary_margin * 2 and pred_vel[1] < 0:
            dangerous = True
            reasons.append(f"moving toward bottom boundary (y={pred_pos[1]:.2f}, vy={pred_vel[1]:.2f})")
        elif pred_pos[1] > self.world_bounds[1] - self.boundary_margin * 2 and pred_vel[1] > 0:
            dangerous = True
            reasons.append(f"moving toward top boundary (y={pred_pos[1]:.2f}, vy={pred_vel[1]:.2f})")

        if dangerous:
            return RuleViolation(
                rule_name="momentum_check",
                violated=True,
                severity=RuleSeverity.WARNING,
                message=f"Dangerous momentum detected: {'; '.join(reasons)}.",
                details={
                    "predicted_position": pred_pos.tolist(),
                    "predicted_velocity": pred_vel.tolist(),
                    "reasons": reasons
                }
            )

        return RuleViolation(
            rule_name="momentum_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message="Momentum check passed (no dangerous trajectory toward boundary).",
            details={}
        )

    def _check_trap(self, ctx: Dict[str, Any]) -> RuleViolation:
        """Rule: Detect if spacecraft is trapped in repeated unsafe states."""
        position_history = ctx.get("position_history", [])
        rejection_count = ctx.get("rejection_count", 0)

        if rejection_count >= 5:
            return RuleViolation(
                rule_name="trap_check",
                violated=True,
                severity=RuleSeverity.EMERGENCY,
                message=f"Escape mode activated due to repeated unsafe states "
                        f"({rejection_count} consecutive rejections).",
                details={
                    "rejection_count": rejection_count,
                    "threshold": 5
                }
            )

        # Check for oscillation in position history
        if len(position_history) >= 10:
            recent = position_history[-10:]
            # Check if positions are oscillating between few points
            unique_positions = set()
            for pos in recent:
                rounded = (round(pos[0], 1), round(pos[1], 1))
                unique_positions.add(rounded)

            if len(unique_positions) <= 3:
                return RuleViolation(
                    rule_name="trap_check",
                    violated=True,
                    severity=RuleSeverity.EMERGENCY,
                    message=f"Escape mode activated due to oscillation detected "
                            f"(only {len(unique_positions)} unique positions in last 10 steps).",
                    details={
                        "unique_positions_count": len(unique_positions),
                        "unique_positions": list(unique_positions)
                    }
                )

        return RuleViolation(
            rule_name="trap_check",
            violated=False,
            severity=RuleSeverity.INFO,
            message="Trap detection check passed.",
            details={"rejection_count": rejection_count}
        )
