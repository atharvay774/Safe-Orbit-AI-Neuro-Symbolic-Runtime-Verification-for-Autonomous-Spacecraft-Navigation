"""
Trap Detector for Neuro-Symbolic Spacecraft Navigation.

Detects when the spacecraft is trapped in unsafe cycles,
repeated states, or oscillating patterns that indicate
the RL policy cannot find a safe path forward.
"""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class TrapDetection:
    """Result of trap detection analysis."""
    is_trapped: bool
    trap_type: str  # "none", "oscillation", "stuck", "rejection_loop", "corner"
    confidence: float  # 0.0 to 1.0
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_trapped": self.is_trapped,
            "trap_type": self.trap_type,
            "confidence": self.confidence,
            "details": self.details
        }


class TrapDetector:
    """
    Detects trap conditions in spacecraft navigation.

    Trap conditions include:
    - Oscillation: spacecraft bouncing between positions
    - Stuck: spacecraft unable to move from current area
    - Rejection loop: consecutive action rejections by verifier
    - Corner trap: spacecraft stuck in a corner with no safe moves
    """

    def __init__(
        self,
        history_window: int = 10,
        position_revisit_threshold: int = 3,
        oscillation_threshold: int = 4,
        rejection_threshold: int = 5,
        position_tolerance: float = 0.5
    ):
        self.history_window = history_window
        self.position_revisit_threshold = position_revisit_threshold
        self.oscillation_threshold = oscillation_threshold
        self.rejection_threshold = rejection_threshold
        self.position_tolerance = position_tolerance

        # Internal state
        self._rejection_count = 0
        self._position_history: List[np.ndarray] = []

    def update(self, position: np.ndarray, was_rejected: bool) -> None:
        """Update trap detector with latest step data."""
        if was_rejected:
            self._rejection_count += 1
        else:
            self._rejection_count = 0

        self._position_history.append(position.copy())
        if len(self._position_history) > self.history_window * 2:
            self._position_history = self._position_history[-self.history_window * 2:]

    def detect(self) -> TrapDetection:
        """
        Analyze current state for trap conditions.

        Returns:
            TrapDetection result
        """
        # Check rejection loop
        if self._rejection_count >= self.rejection_threshold:
            return TrapDetection(
                is_trapped=True,
                trap_type="rejection_loop",
                confidence=min(1.0, self._rejection_count / (self.rejection_threshold * 2)),
                details={
                    "rejection_count": self._rejection_count,
                    "threshold": self.rejection_threshold,
                    "message": f"Escape mode activated due to repeated unsafe states "
                               f"({self._rejection_count} consecutive rejections)."
                }
            )

        # Check for oscillation
        if len(self._position_history) >= self.history_window:
            recent = self._position_history[-self.history_window:]
            osc = self._detect_oscillation(recent)
            if osc.is_trapped:
                return osc

        # Check for stuck condition
        if len(self._position_history) >= 5:
            stuck = self._detect_stuck()
            if stuck.is_trapped:
                return stuck

        return TrapDetection(
            is_trapped=False,
            trap_type="none",
            confidence=0.0,
            details={"rejection_count": self._rejection_count}
        )

    def _detect_oscillation(self, positions: List[np.ndarray]) -> TrapDetection:
        """Detect oscillating position pattern."""
        # Round positions to detect revisits
        unique_positions = set()
        for pos in positions:
            rounded = (round(pos[0], 1), round(pos[1], 1))
            unique_positions.add(rounded)

        if len(unique_positions) <= 3 and len(positions) >= self.history_window:
            # Count direction changes
            direction_changes = 0
            for i in range(2, len(positions)):
                prev_dir = positions[i-1] - positions[i-2]
                curr_dir = positions[i] - positions[i-1]
                if np.dot(prev_dir, curr_dir) < 0:
                    direction_changes += 1

            if direction_changes >= self.oscillation_threshold:
                return TrapDetection(
                    is_trapped=True,
                    trap_type="oscillation",
                    confidence=min(1.0, direction_changes / (len(positions) * 0.6)),
                    details={
                        "unique_positions": len(unique_positions),
                        "direction_changes": direction_changes,
                        "message": f"Oscillation detected: {direction_changes} direction changes "
                                   f"with only {len(unique_positions)} unique positions."
                    }
                )

        return TrapDetection(is_trapped=False, trap_type="none", confidence=0.0, details={})

    def _detect_stuck(self) -> TrapDetection:
        """Detect if spacecraft is stuck in a small area."""
        if len(self._position_history) < 5:
            return TrapDetection(is_trapped=False, trap_type="none", confidence=0.0, details={})

        recent = self._position_history[-5:]
        positions_array = np.array(recent)
        spread = np.std(positions_array, axis=0)
        max_spread = float(np.max(spread))

        if max_spread < self.position_tolerance:
            return TrapDetection(
                is_trapped=True,
                trap_type="stuck",
                confidence=min(1.0, (self.position_tolerance - max_spread) / self.position_tolerance),
                details={
                    "position_spread": max_spread,
                    "tolerance": self.position_tolerance,
                    "message": f"Spacecraft stuck: position spread ({max_spread:.2f}) below tolerance."
                }
            )

        return TrapDetection(is_trapped=False, trap_type="none", confidence=0.0, details={})

    def reset(self) -> None:
        """Reset trap detector state."""
        self._rejection_count = 0
        self._position_history = []

    @property
    def rejection_count(self) -> int:
        """Current consecutive rejection count."""
        return self._rejection_count
