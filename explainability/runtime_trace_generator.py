"""
Runtime Trace Generator for Neuro-Symbolic Spacecraft Navigation.

Generates complete runtime traces that document the full
decision-making pipeline for each simulation step.
"""

from __future__ import annotations
import json
import os
import time
from typing import Dict, Any, List, Optional
import numpy as np

from explainability.verifier_reasoning import VerifierReasoning, ReasoningEntry
from agents.action_mapper import ActionMapper
from environment.physics_engine import PhysicsEngine


class RuntimeTraceGenerator:
    """
    Generates complete runtime decision traces.

    For each step, produces a trace documenting:
    1. Input state
    2. RL agent proposal
    3. Verifier prediction
    4. Safety evaluation
    5. Decision (approve/reject)
    6. Replanning (if triggered)
    7. Final action executed
    8. Outcome

    Traces can be saved as text or JSON for post-mission analysis.
    """

    def __init__(
        self,
        output_dir: str = "outputs/explanations",
        verbose: bool = True
    ):
        self.output_dir = output_dir
        self.verbose = verbose
        self._traces: List[Dict[str, Any]] = []
        self._start_time = time.time()

    def generate_trace(
        self,
        step: int,
        position: np.ndarray,
        velocity: np.ndarray,
        proposed_action: int,
        predicted_position: np.ndarray,
        predicted_velocity: np.ndarray,
        verifier_approved: bool,
        verifier_reason: str,
        risk_score: float,
        violated_rules: List[str],
        replanned: bool,
        replanned_action: int,
        final_action: int,
        escape_mode: bool,
        reasoning_entry: Optional[ReasoningEntry] = None
    ) -> Dict[str, Any]:
        """
        Generate a complete runtime trace for one step.
        """
        trace = {
            "step": step,
            "timestamp_ms": (time.time() - self._start_time) * 1000,
            "input_state": {
                "position": position.tolist() if isinstance(position, np.ndarray) else list(position),
                "velocity": velocity.tolist() if isinstance(velocity, np.ndarray) else list(velocity)
            },
            "rl_proposal": {
                "action_id": proposed_action,
                "action_name": ActionMapper.get_action_name(proposed_action)
            },
            "verifier_prediction": {
                "predicted_position": predicted_position.tolist() if isinstance(predicted_position, np.ndarray) else list(predicted_position),
                "predicted_velocity": predicted_velocity.tolist() if isinstance(predicted_velocity, np.ndarray) else list(predicted_velocity),
            },
            "safety_evaluation": {
                "approved": verifier_approved,
                "reason": verifier_reason,
                "risk_score": risk_score,
                "violated_rules": violated_rules
            },
            "decision": {
                "replanned": replanned,
                "replanned_action": replanned_action,
                "replanned_action_name": ActionMapper.get_action_name(replanned_action) if replanned else None,
                "final_action": final_action,
                "final_action_name": ActionMapper.get_action_name(final_action),
                "escape_mode": escape_mode
            },
            "causal_reasoning": reasoning_entry.causal_chain if reasoning_entry else []
        }

        self._traces.append(trace)
        return trace

    def save_traces(self, filename: Optional[str] = None) -> str:
        """Save all traces to JSON file."""
        os.makedirs(self.output_dir, exist_ok=True)

        if filename is None:
            filename = f"runtime_trace_{int(time.time())}.json"

        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w") as f:
            json.dump({"traces": self._traces}, f, indent=2)

        return filepath

    def save_text_trace(self, filename: Optional[str] = None) -> str:
        """Save traces as human-readable text."""
        os.makedirs(self.output_dir, exist_ok=True)

        if filename is None:
            filename = f"verifier_trace_{int(time.time())}.txt"

        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w") as f:
            f.write("=" * 70 + "\n")
            f.write("RUNTIME VERIFIER TRACE\n")
            f.write("Neuro-Symbolic Spacecraft Navigation System\n")
            f.write("=" * 70 + "\n\n")

            for trace in self._traces:
                f.write(f"--- Step {trace['step']} ---\n")
                f.write(f"  Input: pos=({trace['input_state']['position'][0]:.2f}, "
                       f"{trace['input_state']['position'][1]:.2f}) "
                       f"vel=({trace['input_state']['velocity'][0]:.2f}, "
                       f"{trace['input_state']['velocity'][1]:.2f})\n")
                f.write(f"  RL Proposed: [{trace['rl_proposal']['action_id']}] "
                       f"{trace['rl_proposal']['action_name']}\n")
                f.write(f"  Predicted: pos=({trace['verifier_prediction']['predicted_position'][0]:.2f}, "
                       f"{trace['verifier_prediction']['predicted_position'][1]:.2f})\n")

                verdict = "APPROVED" if trace['safety_evaluation']['approved'] else "REJECTED"
                f.write(f"  Verifier: {verdict} (risk={trace['safety_evaluation']['risk_score']:.3f})\n")

                if not trace['safety_evaluation']['approved']:
                    f.write(f"  Reason: {trace['safety_evaluation']['reason'][:100]}\n")
                    if trace['safety_evaluation']['violated_rules']:
                        f.write(f"  Violated: {', '.join(trace['safety_evaluation']['violated_rules'])}\n")

                if trace['decision']['replanned']:
                    f.write(f"  Replanned to: [{trace['decision']['replanned_action']}] "
                           f"{trace['decision']['replanned_action_name']}\n")

                f.write(f"  Final Action: [{trace['decision']['final_action']}] "
                       f"{trace['decision']['final_action_name']}\n")

                if trace['decision']['escape_mode']:
                    f.write(f"  *** ESCAPE MODE ACTIVE ***\n")

                if trace.get('causal_reasoning'):
                    f.write(f"  Causal Chain:\n")
                    for chain_item in trace['causal_reasoning']:
                        f.write(f"    {chain_item}\n")

                f.write("\n")

        return filepath

    def get_traces(self) -> List[Dict[str, Any]]:
        """Return all traces."""
        return self._traces

    def reset(self) -> None:
        """Reset traces for new mission."""
        self._traces = []
        self._start_time = time.time()
