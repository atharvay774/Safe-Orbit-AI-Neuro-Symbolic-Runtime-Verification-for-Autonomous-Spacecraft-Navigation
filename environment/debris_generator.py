"""
Debris Generator for Neuro-Symbolic Spacecraft Navigation.

Generates orbital debris objects with configurable positions,
velocities, and boundary behavior. Supports both predefined
and random debris generation.
"""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Any, Optional, Tuple


class DebrisGenerator:
    """
    Generates debris objects for the space environment.

    Supports:
    - Predefined debris with fixed positions and velocities
    - Random debris generation with configurable parameters
    - Consistent seeding for reproducibility
    """

    def __init__(
        self,
        world_width: float = 10.0,
        world_height: float = 10.0,
        speed_range: Tuple[float, float] = (0.1, 0.5),
        boundary_behavior: str = "bounce",
        debris_size: float = 0.3,
        seed: Optional[int] = None
    ):
        self.world_width = world_width
        self.world_height = world_height
        self.speed_range = speed_range
        self.boundary_behavior = boundary_behavior
        self.debris_size = debris_size
        self.rng = np.random.RandomState(seed)

    def generate_predefined(
        self,
        predefined_configs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Generate debris from predefined configuration.

        Args:
            predefined_configs: List of dicts with 'position' and 'velocity' keys

        Returns:
            List of debris configuration dicts
        """
        debris_list = []
        for i, config in enumerate(predefined_configs):
            debris_list.append({
                "id": i,
                "position": np.array(config["position"], dtype=np.float64),
                "velocity": np.array(config["velocity"], dtype=np.float64),
                "size": config.get("size", self.debris_size)
            })
        return debris_list

    def generate_random(
        self,
        count: int,
        exclude_positions: Optional[List[np.ndarray]] = None,
        min_separation: float = 1.5
    ) -> List[Dict[str, Any]]:
        """
        Generate random debris objects.

        Args:
            count: Number of debris to generate
            exclude_positions: Positions to avoid (e.g., spacecraft, target)
            min_separation: Minimum distance between debris objects

        Returns:
            List of debris configuration dicts
        """
        debris_list = []
        all_positions = list(exclude_positions) if exclude_positions else []

        for i in range(count):
            position = self._random_position(all_positions, min_separation)
            velocity = self._random_velocity()

            debris_list.append({
                "id": i,
                "position": position,
                "velocity": velocity,
                "size": self.debris_size
            })
            all_positions.append(position)

        return debris_list

    def _random_position(
        self,
        existing_positions: List[np.ndarray],
        min_separation: float
    ) -> np.ndarray:
        """Generate a random position that maintains minimum separation."""
        margin = 1.0
        max_attempts = 1000

        for _ in range(max_attempts):
            x = self.rng.uniform(margin, self.world_width - margin)
            y = self.rng.uniform(margin, self.world_height - margin)
            candidate = np.array([x, y], dtype=np.float64)

            # Check separation from existing positions
            valid = True
            for pos in existing_positions:
                if np.linalg.norm(candidate - pos) < min_separation:
                    valid = False
                    break

            if valid:
                return candidate

        # Fallback: place anyway (should rarely happen)
        x = self.rng.uniform(margin, self.world_width - margin)
        y = self.rng.uniform(margin, self.world_height - margin)
        return np.array([x, y], dtype=np.float64)

    def _random_velocity(self) -> np.ndarray:
        """Generate a random velocity vector within speed range."""
        angle = self.rng.uniform(0, 2 * np.pi)
        speed = self.rng.uniform(self.speed_range[0], self.speed_range[1])
        return np.array([speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float64)

    def generate_from_config(self, env_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate debris from environment configuration dict.

        Args:
            env_config: Environment configuration dictionary

        Returns:
            List of debris configuration dicts
        """
        debris_config = env_config.get("debris", {})
        count = debris_config.get("count", 5)
        use_predefined = env_config.get("use_predefined_debris", True)
        randomize = env_config.get("randomize_debris", False)

        if use_predefined and not randomize and "predefined" in debris_config:
            return self.generate_predefined(debris_config["predefined"])
        else:
            # Exclude spacecraft start and target positions
            spacecraft_pos = np.array(env_config.get("spacecraft", {}).get("start_position", [1.0, 1.0]))
            target_pos = np.array(env_config.get("target", {}).get("position", [9.0, 9.0]))
            return self.generate_random(
                count=count,
                exclude_positions=[spacecraft_pos, target_pos],
                min_separation=1.5
            )
