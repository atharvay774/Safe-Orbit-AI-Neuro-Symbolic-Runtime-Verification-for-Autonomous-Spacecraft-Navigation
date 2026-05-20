"""
Policy Loader for Neuro-Symbolic Spacecraft Navigation.

Handles loading and management of trained RL models (PPO).
Supports loading from file and provides fallback policies
for when no trained model is available.
"""

from __future__ import annotations
import os
import numpy as np
from typing import Optional, Dict, Any

try:
    from stable_baselines3 import PPO
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False


class PolicyLoader:
    """
    Loads and manages RL policy models.
    
    Supports:
    - Loading trained PPO models from disk
    - Creating fresh PPO models for training
    - Providing fallback heuristic policy when no model exists
    """
    
    def __init__(
        self,
        model_path: str = "models/spacecraft_ppo.zip",
        verbose: bool = True
    ):
        self.model_path = model_path
        self.verbose = verbose
        self.model = None
        self._model_loaded = False
    
    def load_model(self, env=None) -> bool:
        """
        Load a trained PPO model from disk.
        
        Args:
            env: Gymnasium environment (required for model loading)
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        if not HAS_SB3:
            if self.verbose:
                print("  [PolicyLoader] stable-baselines3 not available, using heuristic policy.")
            return False
        
        # Check if model file exists
        if not os.path.exists(self.model_path):
            if self.verbose:
                print(f"  [PolicyLoader] Model not found at {self.model_path}, using heuristic policy.")
            return False
        
        try:
            if env is not None:
                self.model = PPO.load(self.model_path, env=env)
            else:
                self.model = PPO.load(self.model_path)
            self._model_loaded = True
            if self.verbose:
                print(f"  [PolicyLoader] PPO model loaded from {self.model_path}")
            return True
        except Exception as e:
            if self.verbose:
                print(f"  [PolicyLoader] Failed to load model: {e}")
            return False
    
    def create_model(self, env, config: Optional[Dict[str, Any]] = None):
        """
        Create a new PPO model for training.
        
        Args:
            env: Gymnasium environment
            config: PPO configuration dict
            
        Returns:
            PPO model instance
        """
        if not HAS_SB3:
            raise RuntimeError("stable-baselines3 is required for model creation.")
        
        if config is None:
            config = {
                "policy": "MlpPolicy",
                "learning_rate": 0.0003,
                "n_steps": 2048,
                "batch_size": 64,
                "n_epochs": 10,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "verbose": 1
            }
        
        self.model = PPO(
            policy=config.get("policy", "MlpPolicy"),
            env=env,
            learning_rate=config.get("learning_rate", 0.0003),
            n_steps=config.get("n_steps", 2048),
            batch_size=config.get("batch_size", 64),
            n_epochs=config.get("n_epochs", 10),
            gamma=config.get("gamma", 0.99),
            gae_lambda=config.get("gae_lambda", 0.95),
            clip_range=config.get("clip_range", 0.2),
            verbose=config.get("verbose", 1)
        )
        
        return self.model
    
    def train_model(self, total_timesteps: int = 50000, save_path: Optional[str] = None) -> None:
        """
        Train the PPO model.
        
        Args:
            total_timesteps: Number of training timesteps
            save_path: Path to save trained model
        """
        if self.model is None:
            raise RuntimeError("No model created. Call create_model() first.")
        
        if self.verbose:
            print(f"  [PolicyLoader] Training PPO for {total_timesteps} timesteps...")
        
        self.model.learn(total_timesteps=total_timesteps)
        
        if save_path is None:
            save_path = self.model_path
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model.save(save_path)
        self._model_loaded = True
        
        if self.verbose:
            print(f"  [PolicyLoader] Model saved to {save_path}")
    
    @property
    def is_loaded(self) -> bool:
        """Whether a trained model is loaded."""
        return self._model_loaded and self.model is not None
    
    @property
    def model_instance(self):
        """Return the raw model instance."""
        return self.model
