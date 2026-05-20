"""
Mission Logger for Neuro-Symbolic Spacecraft Navigation.

High-level mission logging that captures the overall mission
progress, key milestones, and final outcomes.
"""

from __future__ import annotations
import json
import os
import time
from typing import Dict, Any, List, Optional
import numpy as np


class MissionLogger:
    """
    High-level mission event and progress logger.

    Captures mission milestones, phase transitions, and
    final mission outcomes for reporting and analysis.
    """

    def __init__(self, output_dir: str = "outputs/logs"):
        self.output_dir = output_dir
        self.mission_start_time = time.time()
        self.milestones: List[Dict[str, Any]] = []
        self.mission_outcome: Optional[Dict[str, Any]] = None
        self._phase = "initialization"

    def log_milestone(self, step: int, milestone: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Log a mission milestone."""
        self.milestones.append({
            "step": step,
            "timestamp": time.time() - self.mission_start_time,
            "phase": self._phase,
            "milestone": milestone,
            "details": details or {}
        })
        print(f"  📍 Mission Milestone [Step {step}]: {milestone}")

    def set_phase(self, phase: str) -> None:
        """Set current mission phase."""
        self._phase = phase

    def log_mission_start(self, config: Dict[str, Any]) -> None:
        """Log mission start with configuration."""
        self.mission_start_time = time.time()
        self.set_phase("active")
        self.log_milestone(0, "Mission Started", {
            "world_size": config.get("world_size", [10.0, 10.0]),
            "start_position": config.get("start_position", [1.0, 1.0]),
            "target_position": config.get("target_position", [9.0, 9.0]),
            "debris_count": config.get("debris_count", 5),
            "max_steps": config.get("max_steps", 200)
        })

    def log_mission_end(
        self,
        step: int,
        success: bool,
        total_reward: float,
        position: np.ndarray,
        target_reached: bool,
        stats: Dict[str, Any]
    ) -> None:
        """Log mission end with outcome."""
        self.mission_outcome = {
            "step": step,
            "success": success,
            "total_reward": total_reward,
            "final_position": position.tolist() if isinstance(position, np.ndarray) else list(position),
            "target_reached": target_reached,
            "duration_s": time.time() - self.mission_start_time,
            "statistics": stats
        }

        status = "SUCCESS" if success else "FAILURE"
        self.log_milestone(step, f"Mission {status}", self.mission_outcome)
        self.set_phase("completed")

    def log_escape_event(self, step: int, reason: str) -> None:
        """Log escape mode activation."""
        self.log_milestone(step, f"Escape Mode Activated", {"reason": reason})

    def save_mission_log(self, filename: Optional[str] = None) -> str:
        """Save mission log to file."""
        os.makedirs(self.output_dir, exist_ok=True)

        if filename is None:
            filename = f"mission_{int(time.time())}.json"

        filepath = os.path.join(self.output_dir, filename)

        log_data = {
            "mission_duration_s": time.time() - self.mission_start_time,
            "phase": self._phase,
            "milestones": self.milestones,
            "outcome": self.mission_outcome
        }

        with open(filepath, "w") as f:
            json.dump(log_data, f, indent=2)

        return filepath

    def generate_mission_report(self) -> str:
        """Generate a human-readable mission report."""
        lines = []
        lines.append("=" * 60)
        lines.append("MISSION REPORT")
        lines.append("=" * 60)
        lines.append("")

        if self.mission_outcome:
            outcome = self.mission_outcome
            status = "SUCCESS" if outcome["success"] else "FAILURE"
            lines.append(f"Mission Status:    {status}")
            lines.append(f"Steps Taken:       {outcome['step']}")
            lines.append(f"Total Reward:      {outcome['total_reward']:.1f}")
            lines.append(f"Target Reached:    {'Yes' if outcome['target_reached'] else 'No'}")
            lines.append(f"Final Position:    ({outcome['final_position'][0]:.2f}, {outcome['final_position'][1]:.2f})")
            lines.append(f"Duration:          {outcome['duration_s']:.1f}s")
            lines.append("")

            if "statistics" in outcome:
                lines.append("Statistics:")
                for key, value in outcome["statistics"].items():
                    if isinstance(value, float):
                        lines.append(f"  {key}: {value:.3f}")
                    else:
                        lines.append(f"  {key}: {value}")

        lines.append("")
        lines.append("Milestones:")
        for ms in self.milestones:
            lines.append(f"  [Step {ms['step']}] {ms['milestone']}")

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset mission logger for new mission."""
        self.milestones = []
        self.mission_outcome = None
        self._phase = "initialization"
        self.mission_start_time = time.time()
