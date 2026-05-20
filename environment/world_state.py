"""
World State Manager for Neuro-Symbolic Spacecraft Navigation.

Manages the complete state of the simulation world including
spacecraft position/velocity, debris objects, target, and history.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class DebrisState:
    """State of a single debris object."""
    debris_id: int
    position: np.ndarray      # [x, y]
    velocity: np.ndarray      # [vx, vy]
    size: float = 0.3

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.debris_id,
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "size": self.size
        }


@dataclass
class SpacecraftState:
    """State of the spacecraft."""
    position: np.ndarray      # [x, y]
    velocity: np.ndarray      # [vx, vy]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist()
        }


class WorldState:
    """
    Complete world state manager.

    Tracks spacecraft, debris, target, and provides state queries
    for the verifier and other modules.
    """

    def __init__(
        self,
        world_width: float = 10.0,
        world_height: float = 10.0,
        spacecraft_pos: Optional[np.ndarray] = None,
        spacecraft_vel: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        target_tolerance: float = 0.5,
        track_history: bool = True,
        history_length: int = 200
    ):
        self.world_width = world_width
        self.world_height = world_height
        self.target_position = target_pos if target_pos is not None else np.array([9.0, 9.0])
        self.target_tolerance = target_tolerance
        self.track_history = track_history
        self.history_length = history_length

        # Initialize spacecraft
        self.spacecraft = SpacecraftState(
            position=spacecraft_pos.copy() if spacecraft_pos is not None else np.array([1.0, 1.0]),
            velocity=spacecraft_vel.copy() if spacecraft_vel is not None else np.array([0.0, 0.0])
        )

        # Debris list
        self.debris_list: List[DebrisState] = []

        # History tracking
        self.spacecraft_history: List[np.ndarray] = []
        self.debris_history: List[List[np.ndarray]] = []
        self.intervention_positions: List[np.ndarray] = []  # Where interventions occurred

        if self.track_history:
            self.spacecraft_history.append(self.spacecraft.position.copy())

    def add_debris(self, debris_id: int, position: np.ndarray, velocity: np.ndarray, size: float = 0.3) -> None:
        """Add a debris object to the world."""
        self.debris_list.append(DebrisState(
            debris_id=debris_id,
            position=position.copy(),
            velocity=velocity.copy(),
            size=size
        ))

    def update_spacecraft(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """Update spacecraft state and record history."""
        self.spacecraft.position = position.copy()
        self.spacecraft.velocity = velocity.copy()
        if self.track_history:
            self.spacecraft_history.append(position.copy())
            if len(self.spacecraft_history) > self.history_length:
                self.spacecraft_history.pop(0)

    def update_debris(self, debris_id: int, position: np.ndarray, velocity: np.ndarray) -> None:
        """Update a specific debris object's state."""
        for d in self.debris_list:
            if d.debris_id == debris_id:
                d.position = position.copy()
                d.velocity = velocity.copy()
                break

    def record_intervention(self, position: Optional[np.ndarray] = None) -> None:
        """Record that a safety intervention occurred at a position."""
        pos = position if position is not None else self.spacecraft.position.copy()
        self.intervention_positions.append(pos.copy())

    def record_debris_snapshot(self) -> None:
        """Record current positions of all debris for history."""
        if self.track_history:
            snapshot = [d.position.copy() for d in self.debris_list]
            self.debris_history.append(snapshot)
            if len(self.debris_history) > self.history_length:
                self.debris_history.pop(0)

    def get_spacecraft_state(self) -> SpacecraftState:
        """Return current spacecraft state."""
        return self.spacecraft

    def get_debris_positions(self) -> List[np.ndarray]:
        """Return list of current debris positions."""
        return [d.position.copy() for d in self.debris_list]

    def get_debris_by_id(self, debris_id: int) -> Optional[DebrisState]:
        """Get debris state by ID."""
        for d in self.debris_list:
            if d.debris_id == debris_id:
                return d
        return None

    def is_target_reached(self) -> bool:
        """Check if spacecraft has reached the target."""
        dist = np.linalg.norm(self.spacecraft.position - self.target_position)
        return dist <= self.target_tolerance

    def distance_to_target(self) -> float:
        """Compute distance from spacecraft to target."""
        return float(np.linalg.norm(self.spacecraft.position - self.target_position))

    def min_distance_to_debris(self) -> float:
        """Compute minimum distance from spacecraft to any debris."""
        if not self.debris_list:
            return float('inf')
        return min(float(np.linalg.norm(self.spacecraft.position - d.position)) for d in self.debris_list)

    def nearest_debris_id(self) -> int:
        """Return ID of nearest debris object."""
        if not self.debris_list:
            return -1
        distances = [(d.debris_id, float(np.linalg.norm(self.spacecraft.position - d.position))) for d in self.debris_list]
        return min(distances, key=lambda x: x[1])[0]

    def get_observation(self) -> np.ndarray:
        """
        Build observation vector for RL agent.

        Observation includes:
        - spacecraft position (2)
        - spacecraft velocity (2)
        - relative target vector (2)
        - distance to target (1)
        - for each debris: relative position (2), relative velocity (2), distance (1)

        Returns:
            np.ndarray: Flattened observation vector
        """
        obs = []
        obs.extend(self.spacecraft.position.tolist())
        obs.extend(self.spacecraft.velocity.tolist())

        # Relative target
        rel_target = self.target_position - self.spacecraft.position
        obs.extend(rel_target.tolist())
        obs.append(float(np.linalg.norm(rel_target)))

        # Debris info (pad to fixed size for 5 debris)
        max_debris = 5
        for i in range(max_debris):
            if i < len(self.debris_list):
                d = self.debris_list[i]
                rel_pos = d.position - self.spacecraft.position
                obs.extend(rel_pos.tolist())
                obs.extend(d.velocity.tolist())
                obs.append(float(np.linalg.norm(rel_pos)))
            else:
                obs.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        return np.array(obs, dtype=np.float32)

    def get_state_dict(self) -> Dict[str, Any]:
        """Return complete world state as dictionary."""
        return {
            "spacecraft": self.spacecraft.to_dict(),
            "debris": [d.to_dict() for d in self.debris_list],
            "target": self.target_position.tolist(),
            "target_reached": self.is_target_reached(),
            "distance_to_target": self.distance_to_target(),
            "min_distance_to_debris": self.min_distance_to_debris(),
            "world_size": [self.world_width, self.world_height]
        }

    def reset(
        self,
        spacecraft_pos: Optional[np.ndarray] = None,
        spacecraft_vel: Optional[np.ndarray] = None
    ) -> None:
        """Reset world state to initial conditions."""
        self.spacecraft.position = spacecraft_pos.copy() if spacecraft_pos is not None else np.array([1.0, 1.0])
        self.spacecraft.velocity = spacecraft_vel.copy() if spacecraft_vel is not None else np.array([0.0, 0.0])
        self.spacecraft_history = []
        self.debris_history = []
        self.intervention_positions = []
        if self.track_history:
            self.spacecraft_history.append(self.spacecraft.position.copy())
