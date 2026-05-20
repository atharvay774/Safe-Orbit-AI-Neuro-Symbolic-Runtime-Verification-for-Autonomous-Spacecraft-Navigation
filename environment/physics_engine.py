"""
Physics Engine for Neuro-Symbolic Spacecraft Navigation.

Handles all physics computations including:
- Action application (thrust to velocity delta)
- Velocity/position integration
- Speed clamping
- Debris motion with boundary behavior
- State prediction for verifier
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple, Optional


# Action space: 9 discrete maneuvers
ACTION_MAP: Dict[int, Tuple[str, np.ndarray]] = {
    0: ("hover",      np.array([0.0, 0.0])),
    1: ("up",         np.array([0.0, 1.0])),
    2: ("down",       np.array([0.0, -1.0])),
    3: ("left",       np.array([-1.0, 0.0])),
    4: ("right",      np.array([1.0, 0.0])),
    5: ("up_right",   np.array([1.0, 1.0])),
    6: ("up_left",    np.array([-1.0, 1.0])),
    7: ("down_right", np.array([1.0, -1.0])),
    8: ("down_left",  np.array([-1.0, -1.0])),
}


class PhysicsEngine:
    """
    Physics simulation engine for the spacecraft navigation world.

    Implements Newtonian-style physics with discrete actions,
    velocity clamping, and debris dynamics.
    """

    def __init__(
        self,
        world_width: float = 10.0,
        world_height: float = 10.0,
        max_speed: float = 2.0,
        max_acceleration: float = 1.5,
        dt: float = 1.0,
        boundary_margin: float = 0.5,
        debris_boundary_behavior: str = "bounce"
    ):
        self.world_width = world_width
        self.world_height = world_height
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.dt = dt
        self.boundary_margin = boundary_margin
        self.debris_boundary_behavior = debris_boundary_behavior

    @staticmethod
    def get_action_name(action_id: int) -> str:
        """Get human-readable name for an action ID."""
        if action_id in ACTION_MAP:
            return ACTION_MAP[action_id][0]
        return f"unknown_{action_id}"

    @staticmethod
    def get_action_vector(action_id: int) -> np.ndarray:
        """Get thrust vector for an action ID."""
        if action_id in ACTION_MAP:
            return ACTION_MAP[action_id][1].copy()
        return np.array([0.0, 0.0])

    @staticmethod
    def get_num_actions() -> int:
        """Return total number of discrete actions."""
        return len(ACTION_MAP)

    @staticmethod
    def get_all_action_ids() -> List[int]:
        """Return list of all action IDs."""
        return list(ACTION_MAP.keys())

    def apply_action(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        action_id: int,
        clamp_speed: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply an action and compute new position and velocity.

        Physics model:
        1. Get thrust vector from action
        2. Scale thrust by dt
        3. new_velocity = velocity + thrust * dt
        4. Clamp velocity magnitude if needed
        5. new_position = position + new_velocity * dt

        Args:
            position: Current position [x, y]
            velocity: Current velocity [vx, vy]
            action_id: Discrete action ID (0-8)
            clamp_speed: Whether to clamp velocity to max_speed

        Returns:
            Tuple of (new_position, new_velocity)
        """
        thrust = self.get_action_vector(action_id)

        # Hover (action 0) acts as emergency brake: zeros out velocity
        # This is critical for the runtime assurance system - when the
        # verifier activates hover mode, the spacecraft must stop immediately.
        if action_id == 0:
            new_velocity = np.array([0.0, 0.0])
            new_position = position.copy()  # No drift when hovering
            return new_position, new_velocity

        new_velocity = velocity + thrust * self.dt

        # Clamp velocity magnitude
        if clamp_speed:
            speed = np.linalg.norm(new_velocity)
            if speed > self.max_speed:
                new_velocity = new_velocity * (self.max_speed / speed)

        new_position = position + new_velocity * self.dt

        return new_position, new_velocity

    def predict_state(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        action_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict next state WITHOUT modifying current state.
        Used by the verifier to look ahead.

        Args:
            position: Current position [x, y]
            velocity: Current velocity [vx, vy]
            action_id: Discrete action ID (0-8)

        Returns:
            Tuple of (predicted_position, predicted_velocity)
        """
        return self.apply_action(position, velocity, action_id, clamp_speed=True)

    def predict_trajectory(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        action_sequence: List[int],
        debris_positions: Optional[List[np.ndarray]] = None,
        debris_velocities: Optional[List[np.ndarray]] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Predict a multi-step trajectory given a sequence of actions.

        Args:
            position: Starting position
            velocity: Starting velocity
            action_sequence: List of action IDs to apply sequentially
            debris_positions: Current debris positions (for prediction)
            debris_velocities: Current debris velocities (for prediction)

        Returns:
            List of (position, velocity) tuples for each predicted step
        """
        trajectory = []
        curr_pos = position.copy()
        curr_vel = velocity.copy()

        for action_id in action_sequence:
            curr_pos, curr_vel = self.apply_action(curr_pos, curr_vel, action_id)
            trajectory.append((curr_pos.copy(), curr_vel.copy()))

        return trajectory

    def move_debris(
        self,
        position: np.ndarray,
        velocity: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update debris position based on its velocity.
        Handle boundary behavior (bounce or wrap).

        Args:
            position: Current debris position [x, y]
            velocity: Current debris velocity [vx, vy]

        Returns:
            Tuple of (new_position, new_velocity)
        """
        new_position = position + velocity * self.dt
        new_velocity = velocity.copy()

        if self.debris_boundary_behavior == "bounce":
            # Bounce off walls
            if new_position[0] <= 0.0 or new_position[0] >= self.world_width:
                new_velocity[0] = -new_velocity[0]
                new_position[0] = np.clip(new_position[0], 0.0, self.world_width)
            if new_position[1] <= 0.0 or new_position[1] >= self.world_height:
                new_velocity[1] = -new_velocity[1]
                new_position[1] = np.clip(new_position[1], 0.0, self.world_height)
        elif self.debris_boundary_behavior == "wrap":
            # Wrap around
            new_position[0] = new_position[0] % self.world_width
            new_position[1] = new_position[1] % self.world_height

        return new_position, new_velocity

    def predict_debris_positions(
        self,
        debris_positions: List[np.ndarray],
        debris_velocities: List[np.ndarray],
        steps: int = 1
    ) -> List[List[np.ndarray]]:
        """
        Predict future debris positions over multiple steps.

        Args:
            debris_positions: Current debris positions
            debris_velocities: Current debris velocities
            steps: Number of steps to predict ahead

        Returns:
            List of debris position lists, one per step
        """
        predictions = []
        curr_positions = [p.copy() for p in debris_positions]
        curr_velocities = [v.copy() for v in debris_velocities]

        for _ in range(steps):
            new_positions = []
            new_velocities = []
            for pos, vel in zip(curr_positions, curr_velocities):
                npos, nvel = self.move_debris(pos, vel)
                new_positions.append(npos)
                new_velocities.append(nvel)
            predictions.append(new_positions)
            curr_positions = new_positions
            curr_velocities = new_velocities

        return predictions

    def is_in_bounds(self, position: np.ndarray, margin: Optional[float] = None) -> bool:
        """
        Check if a position is within world bounds (with optional margin).

        Args:
            position: Position to check [x, y]
            margin: Optional margin from boundaries

        Returns:
            True if position is within bounds
        """
        m = margin if margin is not None else self.boundary_margin
        return (
            m <= position[0] <= self.world_width - m and
            m <= position[1] <= self.world_height - m
        )

    def compute_acceleration(self, velocity: np.ndarray, action_id: int) -> np.ndarray:
        """Compute acceleration vector from current velocity and action."""
        thrust = self.get_action_vector(action_id)
        new_velocity = velocity + thrust * self.dt
        acceleration = (new_velocity - velocity) / self.dt
        return acceleration

    def acceleration_magnitude(self, velocity: np.ndarray, action_id: int) -> float:
        """Compute magnitude of acceleration for a given action."""
        acc = self.compute_acceleration(velocity, action_id)
        return float(np.linalg.norm(acc))

    def distance_between(self, pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        """Compute Euclidean distance between two positions."""
        return float(np.linalg.norm(pos_a - pos_b))
