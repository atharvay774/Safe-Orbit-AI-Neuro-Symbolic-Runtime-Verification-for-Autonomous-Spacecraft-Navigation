"""
Event Tracker for Neuro-Symbolic Spacecraft Navigation.

Tracks significant events during simulation: interventions,
rejections, escape activations, collisions avoided, etc.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum


class EventType(Enum):
    """Types of trackable events."""
    ACTION_PROPOSED = "action_proposed"
    ACTION_APPROVED = "action_approved"
    ACTION_REJECTED = "action_rejected"
    REPLAN_TRIGGERED = "replan_triggered"
    REPLAN_SUCCESS = "replan_success"
    ESCAPE_ACTIVATED = "escape_activated"
    ESCAPE_DEACTIVATED = "escape_deactivated"
    COLLISION_AVOIDED = "collision_avoided"
    BOUNDARY_WARNING = "boundary_warning"
    TARGET_REACHED = "target_reached"
    MISSION_END = "mission_end"
    TRAP_DETECTED = "trap_detected"
    PREDICTIVE_WARNING = "predictive_warning"


@dataclass
class TrackedEvent:
    """A tracked event with timestamp and details."""
    step: int
    event_type: EventType
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "event_type": self.event_type.value,
            "details": self.details
        }


class EventTracker:
    """
    Tracks and categorizes simulation events.

    Provides event counting, filtering, and summary statistics
    for mission analysis and explainability.
    """

    def __init__(self):
        self._events: List[TrackedEvent] = []

    def record(self, step: int, event_type: EventType, details: Optional[Dict[str, Any]] = None) -> None:
        """Record a new event."""
        self._events.append(TrackedEvent(
            step=step,
            event_type=event_type,
            details=details or {}
        ))

    def get_events(self, event_type: Optional[EventType] = None) -> List[TrackedEvent]:
        """Get events, optionally filtered by type."""
        if event_type is None:
            return self._events.copy()
        return [e for e in self._events if e.event_type == event_type]

    def count_events(self, event_type: Optional[EventType] = None) -> int:
        """Count events, optionally filtered by type."""
        if event_type is None:
            return len(self._events)
        return sum(1 for e in self._events if e.event_type == event_type)

    def get_events_in_range(self, start_step: int, end_step: int) -> List[TrackedEvent]:
        """Get events within a step range."""
        return [e for e in self._events if start_step <= e.step <= end_step]

    def get_summary(self) -> Dict[str, Any]:
        """Get event summary statistics."""
        summary = {
            "total_events": len(self._events),
            "events_by_type": {}
        }
        for event_type in EventType:
            count = self.count_events(event_type)
            if count > 0:
                summary["events_by_type"][event_type.value] = count

        # Key metrics
        summary["total_rejections"] = self.count_events(EventType.ACTION_REJECTED)
        summary["total_approvals"] = self.count_events(EventType.ACTION_APPROVED)
        summary["total_replans"] = self.count_events(EventType.REPLAN_TRIGGERED)
        summary["total_escape_activations"] = self.count_events(EventType.ESCAPE_ACTIVATED)
        summary["total_collision_avoidances"] = self.count_events(EventType.COLLISION_AVOIDED)
        summary["target_reached"] = self.count_events(EventType.TARGET_REACHED) > 0

        return summary

    def get_intervention_events(self) -> List[TrackedEvent]:
        """Get all intervention-related events."""
        intervention_types = {
            EventType.ACTION_REJECTED,
            EventType.REPLAN_TRIGGERED,
            EventType.ESCAPE_ACTIVATED,
            EventType.COLLISION_AVOIDED,
            EventType.TRAP_DETECTED
        }
        return [e for e in self._events if e.event_type in intervention_types]

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert all events to list of dicts."""
        return [e.to_dict() for e in self._events]

    def reset(self) -> None:
        """Clear all tracked events."""
        self._events = []
