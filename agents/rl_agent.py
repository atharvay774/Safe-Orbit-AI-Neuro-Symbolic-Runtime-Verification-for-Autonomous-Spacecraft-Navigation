"""
RL Agent for Neuro-Symbolic Spacecraft Navigation.

PPO-based spacecraft navigation agent that proposes actions.
The agent does NOT control safety — it only proposes actions.
The symbolic verifier has final authority over whether
actions are executed.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional

from agents.action_mapper import ActionMapper
from agents.policy_loader import PolicyLoader

try:
    from stable_baselines3 import PPO
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False


class RLAgent:
    """
    Reinforcement Learning spacecraft navigation agent.
    
    Uses PPO policy to propose actions based on environment
    observations. Falls back to a heuristic policy when
    no trained model is available.
    
    IMPORTANT: This agent only PROPOSES actions. The symbolic
    runtime verifier decides whether they are safe to execute.
    """
    
    def __init__(
        self,
        model_path: str = "models/spacecraft_ppo.zip",
        target_position: Optional[np.ndarray] = None,
        verbose: bool = True
    ):
        self.target_position = target_position if target_position is not None else np.array([9.0, 9.0])
        self.verbose = verbose
        
        # Load policy
        self.policy_loader = PolicyLoader(model_path=model_path, verbose=verbose)
        self._heuristic_mode = False
    
    def initialize(self, env=None) -> None:
        """
        Initialize the agent by loading the trained model.
        
        Falls back to heuristic policy if model unavailable.
        """
        loaded = self.policy_loader.load_model(env=env)
        if not loaded:
            self._heuristic_mode = True
            if self.verbose:
                print("  [RLAgent] Operating in heuristic mode (no trained PPO model).")
        else:
            if self.verbose:
                print("  [RLAgent] PPO model loaded successfully.")
    
    def propose_action(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """
        Propose an action based on current observation.
        
        The returned action is a PROPOSAL — it must be verified
        by the runtime verifier before execution.
        
        Args:
            observation: Current environment observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Proposed action ID (0-8)
        """
        if self.policy_loader.is_loaded and self.policy_loader.model is not None:
            try:
                action, _ = self.policy_loader.model.predict(observation, deterministic=deterministic)
                # Ensure action is integer
                if isinstance(action, np.ndarray):
                    action = int(action.item())
                elif isinstance(action, (np.integer,)):
                    action = int(action)
                return max(0, min(8, action))
            except Exception as e:
                if self.verbose:
                    print(f"  [RLAgent] Model prediction failed: {e}, using heuristic.")
                return self._heuristic_action(observation)
        else:
            return self._heuristic_action(observation)
    
    def _heuristic_action(self, observation: np.ndarray) -> int:
        """
        Heuristic policy: move toward target while avoiding nearby debris.
        
        This is used when no trained PPO model is available.
        It provides reasonable (but suboptimal) behavior for demo purposes.
        """
        # Extract position and velocity from observation
        # obs = [pos_x, pos_y, vel_x, vel_y, rel_target_x, rel_target_y, target_dist, ...debris...]
        if len(observation) >= 7:
            pos = np.array([observation[0], observation[1]])
            vel = np.array([observation[2], observation[3]])
            rel_target = np.array([observation[4], observation[5]])
        else:
            # Fallback: move toward target
            rel_target = self.target_position - np.array([5.0, 5.0])
        
        # Direction to target
        target_dist = np.linalg.norm(rel_target)
        if target_dist > 0.1:
            direction = rel_target / target_dist
        else:
            return 0  # Hover if at target
        
        # Check nearby debris risk (from observation)
        debris_risk_direction = np.array([0.0, 0.0])
        if len(observation) >= 32:
            # Each debris: rel_pos(2) + vel(2) + dist(1) = 5 per debris
            for i in range(5):
                base = 7 + i * 5
                if base + 4 < len(observation):
                    rel_debris = np.array([observation[base], observation[base + 1]])
                    debris_dist = observation[base + 4]
                    if debris_dist < 2.0 and debris_dist > 0.01:
                        # Push away from close debris
                        debris_risk_direction -= (rel_debris / debris_dist) * (2.0 - debris_dist)
        
        # Combine target direction and debris avoidance
        combined = direction * 1.0 + debris_risk_direction * 0.5
        
        # Map to nearest discrete action
        if np.linalg.norm(combined) < 0.2:
            return 0  # Hover if no clear direction
        
        combined_norm = combined / np.linalg.norm(combined)
        
        # Find best matching action
        best_action = 0
        best_score = -1.0
        
        for action_id in ActionMapper.get_directional_actions():
            vec = ActionMapper.get_action_vector(action_id)
            vec_norm = vec / (np.linalg.norm(vec) + 1e-8)
            score = float(np.dot(vec_norm, combined_norm))
            if score > best_score:
                best_score = score
                best_action = action_id
        
        # Add some randomness to avoid getting stuck
        if np.random.random() < 0.1:
            return np.random.randint(0, 9)
        
        return best_action
    
    @property
    def is_heuristic(self) -> bool:
        """Whether the agent is using heuristic policy."""
        return self._heuristic_mode
    
    @property
    def mode_name(self) -> str:
        """Return current operating mode name."""
        return "heuristic" if self._heuristic_mode else "PPO"
    
    def get_info(self) -> Dict[str, Any]:
        """Return agent information."""
        return {
            "mode": self.mode_name,
            "heuristic": self._heuristic_mode,
            "model_loaded": self.policy_loader.is_loaded,
            "model_path": self.policy_loader.model_path
        }
