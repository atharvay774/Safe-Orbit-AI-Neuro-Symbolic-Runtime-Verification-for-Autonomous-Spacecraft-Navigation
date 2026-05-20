"""
Spacecraft Environment for Neuro-Symbolic Spacecraft Navigation.

Gymnasium-compatible environment that integrates:
- World state management
- Physics engine
- Dynamic debris generation and motion
- Reward computation
- Episode lifecycle management
"""

from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Optional, Tuple, List
import yaml
import os

from environment.world_state import WorldState
from environment.physics_engine import PhysicsEngine
from environment.debris_generator import DebrisGenerator


class SpacecraftEnv(gym.Env):
    """
    Gymnasium environment for neuro-symbolic spacecraft navigation.

    The spacecraft must navigate from a starting position to a target
    while avoiding dynamic orbital debris. The environment provides
    observations for RL training and supports the verifier integration.
    """

    metadata = {"render_modes": ["human", "ascii"]}

    def __init__(
        self,
        sim_config: Optional[Dict[str, Any]] = None,
        env_config: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None
    ):
        super().__init__()

        # Load configs if not provided
        if sim_config is None:
            sim_config = self._load_config("simulation_config.yaml")
        if env_config is None:
            env_config = self._load_config("environment_config.yaml")

        self.sim_config = sim_config
        self.env_config = env_config
        self.render_mode = render_mode

        # Parse simulation config
        sim = sim_config.get("simulation", {})
        world = env_config.get("world", {})
        physics_cfg = env_config.get("physics", {})
        sc_config = sim_config.get("spacecraft", {})
        tgt_config = sim_config.get("target", {})
        reward_config = sim_config.get("reward", {})

        # World parameters
        self.world_width = world.get("width", 10.0)
        self.world_height = world.get("height", 10.0)
        self.max_steps = sim.get("max_steps", 200)
        self.dt = physics_cfg.get("dt", 1.0)
        self.seed_value = sim.get("seed", 42)

        # Spacecraft parameters
        self.start_position = np.array(sc_config.get("start_position", [1.0, 1.0]), dtype=np.float64)
        self.start_velocity = np.array(sc_config.get("start_velocity", [0.0, 0.0]), dtype=np.float64)
        self.max_speed = sc_config.get("max_speed", 2.0)
        self.max_acceleration = sc_config.get("max_acceleration", 1.5)
        self.safety_radius = sc_config.get("safety_radius", 1.5)

        # Target parameters
        self.target_position = np.array(tgt_config.get("position", [9.0, 9.0]), dtype=np.float64)
        self.target_tolerance = tgt_config.get("tolerance", 0.5)

        # Reward parameters
        self.reward_target = reward_config.get("target_reached", 100.0)
        self.reward_collision = reward_config.get("collision", -100.0)
        self.reward_oob = reward_config.get("out_of_bounds", -50.0)
        self.reward_timestep = reward_config.get("timestep_penalty", -1.0)
        self.reward_closer_target = reward_config.get("closer_to_target", 5.0)
        self.reward_closer_debris = reward_config.get("closer_to_debris", -5.0)
        self.reward_safety_margin = reward_config.get("safety_margin_bonus", 2.0)

        # Build physics engine
        self.physics = PhysicsEngine(
            world_width=self.world_width,
            world_height=self.world_height,
            max_speed=self.max_speed,
            max_acceleration=self.max_acceleration,
            dt=self.dt,
            debris_boundary_behavior=env_config.get("debris", {}).get("boundary_behavior", "bounce")
        )

        # Build debris generator
        self.debris_gen = DebrisGenerator(
            world_width=self.world_width,
            world_height=self.world_height,
            speed_range=(
                env_config.get("debris", {}).get("min_speed", 0.1),
                env_config.get("debris", {}).get("max_speed", 0.5)
            ),
            boundary_behavior=env_config.get("debris", {}).get("boundary_behavior", "bounce"),
            seed=self.seed_value
        )

        # Observation space: spacecraft pos(2) + vel(2) + target_rel(2) + target_dist(1) + 5*debris(5) = 32
        self.obs_size = 2 + 2 + 2 + 1 + 5 * 5  # = 32
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32
        )

        # Action space: 9 discrete actions
        self.action_space = spaces.Discrete(9)

        # State tracking
        self.world_state: Optional[WorldState] = None
        self.current_step = 0
        self.prev_distance_to_target = 0.0
        self.prev_min_debris_distance = 0.0
        self._episode_ended = False

        # History for external access (used by visualization)
        self.episode_history: List[Dict[str, Any]] = []

    @staticmethod
    def _load_config(filename: str) -> Dict[str, Any]:
        """Load a YAML configuration file."""
        config_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs")
        filepath = os.path.join(config_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                return yaml.safe_load(f)
        return {}

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed)

        if seed is not None:
            self.seed_value = seed
            self.debris_gen.rng = np.random.RandomState(seed)

        # Initialize world state
        self.world_state = WorldState(
            world_width=self.world_width,
            world_height=self.world_height,
            spacecraft_pos=self.start_position.copy(),
            spacecraft_vel=self.start_velocity.copy(),
            target_pos=self.target_position.copy(),
            target_tolerance=self.target_tolerance
        )

        # Generate debris
        debris_list = self.debris_gen.generate_from_config(self.env_config)
        for d in debris_list:
            self.world_state.add_debris(d["id"], d["position"], d["velocity"], d.get("size", 0.3))

        self.current_step = 0
        self.prev_distance_to_target = self.world_state.distance_to_target()
        self.prev_min_debris_distance = self.world_state.min_distance_to_debris()
        self._episode_ended = False
        self.episode_history = []

        info = self._get_info()
        obs = self.world_state.get_observation()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment step.

        This is the RAW step - it applies the action directly.
        The verifier should check actions BEFORE calling step().

        Args:
            action: Discrete action ID (0-8)

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        if self._episode_ended:
            return self.world_state.get_observation(), 0.0, True, False, self._get_info()

        self.current_step += 1

        # Get current state
        pos = self.world_state.spacecraft.position.copy()
        vel = self.world_state.spacecraft.velocity.copy()

        # Apply physics
        new_pos, new_vel = self.physics.apply_action(pos, vel, action)

        # Update spacecraft in world state
        self.world_state.update_spacecraft(new_pos, new_vel)

        # Move debris
        for d in self.world_state.debris_list:
            new_dpos, new_dvel = self.physics.move_debris(d.position, d.velocity)
            self.world_state.update_debris(d.debris_id, new_dpos, new_dvel)

        # Record debris snapshot
        self.world_state.record_debris_snapshot()

        # Compute reward
        reward = self._compute_reward(action)

        # Check termination
        terminated = False
        truncated = False

        # Target reached
        if self.world_state.is_target_reached():
            terminated = True
            self._episode_ended = True

        # Collision check
        if self.world_state.min_distance_to_debris() < 0.3:
            terminated = True
            self._episode_ended = True
            reward += self.reward_collision

        # Out of bounds
        if not self.physics.is_in_bounds(new_pos, margin=0.0):
            terminated = True
            self._episode_ended = True
            reward += self.reward_oob

        # Max steps
        if self.current_step >= self.max_steps:
            truncated = True
            self._episode_ended = True

        # Update previous distances
        self.prev_distance_to_target = self.world_state.distance_to_target()
        self.prev_min_debris_distance = self.world_state.min_distance_to_debris()

        # Record step in history
        self._record_step(action, reward, terminated, truncated)

        info = self._get_info()
        obs = self.world_state.get_observation()
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, action: int) -> float:
        """Compute reward for the current step."""
        reward = self.reward_timestep  # Time penalty

        # Target proximity reward
        current_dist = self.world_state.distance_to_target()
        if current_dist < self.prev_distance_to_target:
            reward += self.reward_closer_target
        elif current_dist > self.prev_distance_to_target:
            reward -= 2.0  # Moving away penalty

        # Target reached bonus
        if self.world_state.is_target_reached():
            reward += self.reward_target

        # Debris proximity penalty
        min_debris_dist = self.world_state.min_distance_to_debris()
        if min_debris_dist < self.prev_min_debris_distance:
            reward += self.reward_closer_debris
        elif min_debris_dist > self.safety_radius:
            reward += self.reward_safety_margin

        return reward

    def _record_step(self, action: int, reward: float, terminated: bool, truncated: bool) -> None:
        """Record step data for telemetry and visualization."""
        self.episode_history.append({
            "step": self.current_step,
            "action": action,
            "action_name": PhysicsEngine.get_action_name(action),
            "position": self.world_state.spacecraft.position.copy().tolist(),
            "velocity": self.world_state.spacecraft.velocity.copy().tolist(),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "distance_to_target": self.world_state.distance_to_target(),
            "min_debris_distance": self.world_state.min_distance_to_debris()
        })

    def _get_info(self) -> Dict[str, Any]:
        """Get info dict for current step."""
        return {
            "step": self.current_step,
            "position": self.world_state.spacecraft.position.tolist() if self.world_state else [1.0, 1.0],
            "velocity": self.world_state.spacecraft.velocity.tolist() if self.world_state else [0.0, 0.0],
            "distance_to_target": self.world_state.distance_to_target() if self.world_state else 0.0,
            "min_debris_distance": self.world_state.min_distance_to_debris() if self.world_state else float('inf'),
            "target_reached": self.world_state.is_target_reached() if self.world_state else False
        }

    def get_state_for_verifier(self) -> Dict[str, Any]:
        """
        Get current state formatted for the runtime verifier.

        Returns a dict with all information the verifier needs
        to predict and validate actions.
        """
        if self.world_state is None:
            return {}

        return {
            "spacecraft_position": self.world_state.spacecraft.position.copy(),
            "spacecraft_velocity": self.world_state.spacecraft.velocity.copy(),
            "debris_positions": self.world_state.get_debris_positions(),
            "debris_velocities": [d.velocity.copy() for d in self.world_state.debris_list],
            "target_position": self.target_position.copy(),
            "world_bounds": np.array([self.world_width, self.world_height]),
            "safety_radius": self.safety_radius,
            "max_speed": self.max_speed,
            "max_acceleration": self.max_acceleration,
            "boundary_margin": self.physics.boundary_margin,
            "current_step": self.current_step
        }

    def apply_safe_action(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Apply a verified-safe action. This is the method that should be
        called by the main loop after the verifier approves an action.
        """
        return self.step(action)

    def render(self) -> Optional[str]:
        """Render the environment as ASCII art."""
        if self.render_mode == "ascii" or self.render_mode == "human":
            return self._render_ascii()
        return None

    def _render_ascii(self) -> str:
        """Render ASCII grid representation of the environment."""
        if self.world_state is None:
            return "Environment not initialized"

        grid_size = 20
        cell_w = self.world_width / grid_size
        cell_h = self.world_height / grid_size

        grid = [['.' for _ in range(grid_size)] for _ in range(grid_size)]

        # Place target
        tx = min(int(self.target_position[0] / cell_w), grid_size - 1)
        ty = min(int(self.target_position[1] / cell_h), grid_size - 1)
        grid[grid_size - 1 - ty][tx] = 'T'

        # Place debris
        for d in self.world_state.debris_list:
            dx = min(int(d.position[0] / cell_w), grid_size - 1)
            dy = min(int(d.position[1] / cell_h), grid_size - 1)
            grid[grid_size - 1 - dy][dx] = 'D'

        # Place spacecraft
        sx = min(int(self.world_state.spacecraft.position[0] / cell_w), grid_size - 1)
        sy = min(int(self.world_state.spacecraft.position[1] / cell_h), grid_size - 1)
        grid[grid_size - 1 - sy][sx] = 'S'

        lines = ['+' + '-' * grid_size + '+']
        for row in grid:
            lines.append('|' + ''.join(row) + '|')
        lines.append('+' + '-' * grid_size + '+')

        header = f"Step: {self.current_step} | Pos: ({self.world_state.spacecraft.position[0]:.1f}, {self.world_state.spacecraft.position[1]:.1f}) | Target: ({self.target_position[0]:.0f}, {self.target_position[1]:.0f})"
        return header + '\n' + '\n'.join(lines)

    def close(self) -> None:
        """Clean up environment resources."""
        pass
