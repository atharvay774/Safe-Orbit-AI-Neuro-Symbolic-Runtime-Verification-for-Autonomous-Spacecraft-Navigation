"""
Telemetry Logger for Neuro-Symbolic Spacecraft Navigation.

Logs detailed step-by-step telemetry data for each simulation step.
Records spacecraft state, action proposals, verifier decisions,
and replanning outcomes.
"""

from __future__ import annotations
import json
import os
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import numpy as np

from agents.action_mapper import ActionMapper
from telemetry.event_tracker import EventTracker, EventType


@dataclass
class StepRecord:
    """Complete telemetry record for a single simulation step."""
    step: int
    position: List[float]
    velocity: List[float]
    proposed_action: int
    proposed_action_name: str
    predicted_position: List[float]
    predicted_velocity: List[float]
    verifier_verdict: str
    verifier_reason: str
    risk_score: float
    replanned: bool
    replanned_action: int
    replanned_action_name: str
    reward: float
    mission_status: str
    escape_mode: bool
    intervention: bool
    min_debris_distance: float
    distance_to_target: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "position": self.position,
            "velocity": self.velocity,
            "proposed_action": self.proposed_action,
            "proposed_action_name": self.proposed_action_name,
            "predicted_position": self.predicted_position,
            "predicted_velocity": self.predicted_velocity,
            "verifier_verdict": self.verifier_verdict,
            "verifier_reason": self.verifier_reason,
            "risk_score": self.risk_score,
            "replanned": self.replanned,
            "replanned_action": self.replanned_action,
            "replanned_action_name": self.replanned_action_name,
            "reward": self.reward,
            "mission_status": self.mission_status,
            "escape_mode": self.escape_mode,
            "intervention": self.intervention,
            "min_debris_distance": self.min_debris_distance,
            "distance_to_target": self.distance_to_target
        }


class TelemetryLogger:
    """
    Continuous telemetry logging system.

    Records every step of the simulation with full state information,
    verifier decisions, and replanning outcomes. Provides formatted
    console output and file persistence.
    """

    def __init__(
        self,
        output_dir: str = "outputs/logs",
        verbose: bool = True,
        console_output: bool = True
    ):
        self.output_dir = output_dir
        self.verbose = verbose
        self.console_output = console_output
        self.records: List[StepRecord] = []
        self.event_tracker = EventTracker()
        self._mission_start_time = time.time()

    def log_step(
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
        replanned: bool,
        replanned_action: int,
        reward: float,
        mission_status: str,
        escape_mode: bool,
        intervention: bool,
        min_debris_distance: float,
        distance_to_target: float
    ) -> None:
        """Log a complete step record."""
        record = StepRecord(
            step=step,
            position=position.tolist() if isinstance(position, np.ndarray) else list(position),
            velocity=velocity.tolist() if isinstance(velocity, np.ndarray) else list(velocity),
            proposed_action=proposed_action,
            proposed_action_name=ActionMapper.get_action_name(proposed_action),
            predicted_position=predicted_position.tolist() if isinstance(predicted_position, np.ndarray) else list(predicted_position),
            predicted_velocity=predicted_velocity.tolist() if isinstance(predicted_velocity, np.ndarray) else list(predicted_velocity),
            verifier_verdict="APPROVED" if verifier_approved else "REJECTED",
            verifier_reason=verifier_reason,
            risk_score=risk_score,
            replanned=replanned,
            replanned_action=replanned_action,
            replanned_action_name=ActionMapper.get_action_name(replanned_action),
            reward=reward,
            mission_status=mission_status,
            escape_mode=escape_mode,
            intervention=intervention,
            min_debris_distance=min_debris_distance,
            distance_to_target=distance_to_target
        )

        self.records.append(record)

        # Track events
        if not verifier_approved:
            self.event_tracker.record(step, EventType.ACTION_REJECTED, {
                "action": proposed_action, "reason": verifier_reason
            })
            if intervention:
                self.event_tracker.record(step, EventType.COLLISION_AVOIDED, {
                    "action": proposed_action, "risk_score": risk_score
                })
        else:
            self.event_tracker.record(step, EventType.ACTION_APPROVED, {"action": proposed_action})

        if replanned:
            self.event_tracker.record(step, EventType.REPLAN_TRIGGERED, {
                "original": proposed_action, "replacement": replanned_action
            })
            self.event_tracker.record(step, EventType.REPLAN_SUCCESS, {
                "replacement": replanned_action
            })

        if escape_mode:
            self.event_tracker.record(step, EventType.ESCAPE_ACTIVATED, {"step": step})

        # Console output
        if self.console_output:
            self._print_step(record)

    def _print_step(self, record: StepRecord) -> None:
        """Print formatted step information to console."""
        verdict_color = "✓" if record.verifier_verdict == "APPROVED" else "✗"

        print(f"\n{'─'*60}")
        print(f"  STEP {record.step:4d}  │  {record.mission_status}")
        print(f"{'─'*60}")
        print(f"  Position:       ({record.position[0]:6.2f}, {record.position[1]:6.2f})")
        print(f"  Velocity:       ({record.velocity[0]:6.2f}, {record.velocity[1]:6.2f})")
        print(f"  Proposed:       [{record.proposed_action}] {record.proposed_action_name}")
        print(f"  Predicted Pos:  ({record.predicted_position[0]:6.2f}, {record.predicted_position[1]:6.2f})")
        print(f"  Verifier:       {verdict_color} {record.verifier_verdict}")

        if record.verifier_verdict == "REJECTED":
            print(f"  Reason:         {record.verifier_reason[:80]}")

        if record.replanned:
            print(f"  Replanned:      [{record.replanned_action}] {record.replanned_action_name}")

        print(f"  Risk Score:     {record.risk_score:.3f}")
        print(f"  Min Debris:     {record.min_debris_distance:.2f}")
        print(f"  Target Dist:    {record.distance_to_target:.2f}")
        print(f"  Reward:         {record.reward:+.1f}")

        if record.escape_mode:
            print(f"  🔴 ESCAPE MODE ACTIVE")

    def save_logs(self, filename: Optional[str] = None) -> str:
        """Save telemetry logs to file."""
        os.makedirs(self.output_dir, exist_ok=True)

        if filename is None:
            filename = f"telemetry_{int(time.time())}.json"

        filepath = os.path.join(self.output_dir, filename)

        log_data = {
            "mission_duration_s": time.time() - self._mission_start_time,
            "total_steps": len(self.records),
            "records": [r.to_dict() for r in self.records],
            "event_summary": self.event_tracker.get_summary()
        }

        with open(filepath, "w") as f:
            json.dump(log_data, f, indent=2)

        return filepath

    def save_text_log(self, filename: Optional[str] = None) -> str:
        """Save human-readable text log."""
        os.makedirs(self.output_dir, exist_ok=True)

        if filename is None:
            filename = f"mission_log_{int(time.time())}.txt"

        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w") as f:
            f.write("=" * 70 + "\n")
            f.write("NEURO-SYMBOLIC SPACECRAFT MISSION LOG\n")
            f.write("=" * 70 + "\n\n")

            for record in self.records:
                f.write(f"Step {record.step:4d} | ")
                f.write(f"Pos=({record.position[0]:.2f},{record.position[1]:.2f}) | ")
                f.write(f"Vel=({record.velocity[0]:.2f},{record.velocity[1]:.2f}) | ")
                f.write(f"Action=[{record.proposed_action}]{record.proposed_action_name} | ")
                f.write(f"Verdict={record.verifier_verdict} | ")
                if record.replanned:
                    f.write(f"Replan=[{record.replanned_action}]{record.replanned_action_name} | ")
                f.write(f"Risk={record.risk_score:.3f} | ")
                f.write(f"Debris={record.min_debris_distance:.2f} | ")
                f.write(f"Target={record.distance_to_target:.2f} | ")
                f.write(f"Rwd={record.reward:+.1f}\n")

            f.write("\n" + "=" * 70 + "\n")
            f.write("EVENT SUMMARY\n")
            f.write("=" * 70 + "\n")
            summary = self.event_tracker.get_summary()
            for key, value in summary.items():
                if key != "events_by_type":
                    f.write(f"  {key}: {value}\n")
            if "events_by_type" in summary:
                f.write("\n  Events by type:\n")
                for etype, count in summary["events_by_type"].items():
                    f.write(f"    {etype}: {count}\n")

        return filepath

    def get_records(self) -> List[StepRecord]:
        """Return all step records."""
        return self.records

    def reset(self) -> None:
        """Reset telemetry for new mission."""
        self.records = []
        self.event_tracker.reset()
        self._mission_start_time = time.time()
