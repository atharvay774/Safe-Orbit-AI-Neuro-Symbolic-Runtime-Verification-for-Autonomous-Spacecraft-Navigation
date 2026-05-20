"""
Verifier Reasoning for Neuro-Symbolic Spacecraft Navigation.

Generates detailed, human-readable reasoning for verifier decisions.
Explains WHY actions were rejected, WHICH constraints were violated,
WHEN the violation would occur, and WHICH objects caused the risk.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from verifier.runtime_verifier import VerificationResult
from verifier.safety_rules import RuleViolation, RuleSeverity
from environment.physics_engine import PhysicsEngine


@dataclass
class ReasoningEntry:
    """A single reasoning statement about a verifier decision."""
    step: int
    action_id: int
    action_name: str
    decision: str  # "approved" or "rejected"
    violated_rules: List[str]
    explanation: str
    causal_chain: List[str]
    risk_objects: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "action_id": self.action_id,
            "action_name": self.action_name,
            "decision": self.decision,
            "violated_rules": self.violated_rules,
            "explanation": self.explanation,
            "causal_chain": self.causal_chain,
            "risk_objects": self.risk_objects
        }


class VerifierReasoning:
    """
    Generates causal reasoning for verifier decisions.

    For every verifier decision (approve or reject), this module
    produces a detailed explanation including:
    - What action was proposed
    - What the predicted outcome would be
    - Which safety rules were evaluated
    - Which rules were violated (if any)
    - Why the action was rejected or approved
    - What objects caused the risk
    - What alternative would be safer
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._reasoning_history: List[ReasoningEntry] = []

    def generate_reasoning(
        self,
        step: int,
        verification_result: VerificationResult,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        replanned_action_id: Optional[int] = None
    ) -> ReasoningEntry:
        """
        Generate detailed reasoning for a verifier decision.

        Args:
            step: Current simulation step
            verification_result: Result from the runtime verifier
            current_position: Current spacecraft position
            current_velocity: Current spacecraft velocity
            debris_positions: Current debris positions
            replanned_action_id: Action chosen after replanning (if any)

        Returns:
            ReasoningEntry with complete causal explanation
        """
        result = verification_result

        # Identify violated rules
        violated_rules = [
            v.rule_name for v in result.verdict.violations if v.violated
        ]

        # Build causal chain
        causal_chain = self._build_causal_chain(
            result, current_position, current_velocity, debris_positions
        )

        # Identify risk objects
        risk_objects = self._identify_risk_objects(
            result, current_position, debris_positions
        )

        # Generate explanation
        explanation = self._generate_explanation(
            result, current_position, current_velocity,
            debris_positions, replanned_action_id
        )

        entry = ReasoningEntry(
            step=step,
            action_id=result.action_id,
            action_name=result.action_name,
            decision="approved" if result.approved else "rejected",
            violated_rules=violated_rules,
            explanation=explanation,
            causal_chain=causal_chain,
            risk_objects=risk_objects
        )

        self._reasoning_history.append(entry)
        return entry

    def _build_causal_chain(
        self,
        result: VerificationResult,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> List[str]:
        """Build a causal chain explaining why the action was unsafe."""
        chain = []

        if result.approved:
            chain.append(f"Action '{result.action_name}' satisfies all safety constraints.")
            return chain

        # Chain: Action -> Predicted State -> Constraint Violation -> Rejection
        chain.append(
            f"1. RL agent proposed action '{result.action_name}' "
            f"(action_id={result.action_id})."
        )

        pred_pos = result.verdict.predicted_position
        pred_vel = result.verdict.predicted_velocity

        chain.append(
            f"2. Predicted next state: position=({pred_pos[0]:.2f}, {pred_pos[1]:.2f}), "
            f"velocity=({pred_vel[0]:.2f}, {pred_vel[1]:.2f})."
        )

        violated = [v for v in result.verdict.violations if v.violated]
        for i, v in enumerate(violated):
            chain.append(
                f"3.{i+1}. Safety rule '{v.rule_name}' VIOLATED: {v.message}"
            )

        chain.append(
            f"4. Action '{result.action_name}' REJECTED by symbolic verifier."
        )

        return chain

    def _identify_risk_objects(
        self,
        result: VerificationResult,
        current_position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """Identify which objects caused the safety risk."""
        risk_objects = []

        pred_pos = result.verdict.predicted_position

        for i, dpos in enumerate(debris_positions):
            dist = float(np.linalg.norm(pred_pos - dpos))
            if dist < 3.0:  # Within 3x safety radius
                risk_objects.append({
                    "object_type": "debris",
                    "object_id": i,
                    "position": dpos.tolist(),
                    "distance_to_predicted": dist,
                    "risk_level": "critical" if dist < 1.5 else ("warning" if dist < 2.5 else "caution")
                })

        # Check boundary proximity
        world_size = 10.0
        for dim, name in enumerate(["x", "y"]):
            if pred_pos[dim] < 1.0 or pred_pos[dim] > world_size - 1.0:
                risk_objects.append({
                    "object_type": "boundary",
                    "dimension": name,
                    "predicted_position": pred_pos[dim],
                    "distance_to_boundary": min(pred_pos[dim], world_size - pred_pos[dim]),
                    "risk_level": "critical"
                })

        return risk_objects

    def _generate_explanation(
        self,
        result: VerificationResult,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        replanned_action_id: Optional[int] = None
    ) -> str:
        """Generate a comprehensive human-readable explanation."""
        if result.approved:
            return (
                f"Action '{result.action_name}' is APPROVED for execution. "
                f"All safety constraints satisfied. "
                f"Risk score: {result.verdict.risk_score:.3f}. "
                f"The predicted trajectory maintains safe distance from all debris "
                f"and stays within orbital boundaries."
            )

        parts = []
        violated = [v for v in result.verdict.violations if v.violated]

        # Primary explanation
        parts.append(
            f"Action '{result.action_name}' was REJECTED by the symbolic runtime verifier."
        )

        # Explain each violation
        for v in violated:
            if v.rule_name == "collision_check":
                nearest = v.details.get("nearest_debris_id", "unknown")
                min_dist = v.details.get("min_distance", 0)
                safety_r = v.details.get("safety_radius", 1.5)
                parts.append(
                    f"Collision risk: the predicted position comes within {min_dist:.2f} units "
                    f"of debris object {nearest}, violating the safety radius of {safety_r:.2f}."
                )
            elif v.rule_name == "velocity_check":
                speed = v.details.get("predicted_speed", 0)
                max_spd = v.details.get("max_speed", 2.0)
                parts.append(
                    f"Velocity limit exceeded: predicted speed ({speed:.2f}) exceeds "
                    f"maximum allowed velocity ({max_spd:.2f})."
                )
            elif v.rule_name == "boundary_check":
                parts.append(
                    f"Boundary violation: the predicted trajectory exits the orbital boundary. "
                    f"Emergency hover would be required to prevent loss of spacecraft."
                )
            elif v.rule_name == "momentum_check":
                parts.append(
                    f"Dangerous momentum: the spacecraft is moving toward a boundary "
                    f"with insufficient distance to decelerate safely."
                )
            elif v.rule_name == "acceleration_check":
                accel = v.details.get("acceleration_magnitude", 0)
                parts.append(
                    f"Acceleration limit exceeded: thrust magnitude ({accel:.2f}) "
                    f"exceeds the structural safety limit."
                )
            elif v.rule_name == "trap_check":
                parts.append(
                    f"Trap condition detected: repeated unsafe states indicate the "
                    f"spacecraft is trapped. Escape mode has been activated."
                )
            elif v.rule_name == "predictive_collision":
                step = v.details.get("predicted_step", 0)
                debris_id = v.details.get("debris_id", 0)
                parts.append(
                    f"Predictive warning: collision risk with debris {debris_id} "
                    f"predicted in {step} steps along the current trajectory."
                )

        # Explain replacement
        if replanned_action_id is not None:
            replan_name = PhysicsEngine.get_action_name(replanned_action_id)
            parts.append(
                f"Safe alternative: action '{replan_name}' has been selected "
                f"as a verified-safe replacement maneuver."
            )

        return " ".join(parts)

    def get_history(self) -> List[ReasoningEntry]:
        """Return reasoning history."""
        return self._reasoning_history

    def get_rejection_summary(self) -> Dict[str, Any]:
        """Get summary of all rejections."""
        rejections = [r for r in self._reasoning_history if r.decision == "rejected"]

        rule_counts: Dict[str, int] = {}
        for r in rejections:
            for rule in r.violated_rules:
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        return {
            "total_rejections": len(rejections),
            "rules_violated": rule_counts,
            "most_common_violation": max(rule_counts.items(), key=lambda x: x[1])[0] if rule_counts else None
        }

    def reset(self) -> None:
        """Reset reasoning history."""
        self._reasoning_history = []
