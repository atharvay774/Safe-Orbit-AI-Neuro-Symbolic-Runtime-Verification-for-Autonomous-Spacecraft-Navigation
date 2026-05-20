"""
Action Mapper for Neuro-Symbolic Spacecraft Navigation.

Maps between discrete action IDs, action names, and thrust vectors.
Provides the action space interface for the RL agent and verifier.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple, Optional

# Action space definition: 9 discrete maneuvers
ACTION_DEFINITIONS = {
    0: {"name": "hover",      "vector": np.array([0.0, 0.0]),  "description": "No thrust - maintain position"},
    1: {"name": "up",         "vector": np.array([0.0, 1.0]),  "description": "Thrust upward (+Y)"},
    2: {"name": "down",       "vector": np.array([0.0, -1.0]), "description": "Thrust downward (-Y)"},
    3: {"name": "left",       "vector": np.array([-1.0, 0.0]), "description": "Thrust left (-X)"},
    4: {"name": "right",      "vector": np.array([1.0, 0.0]),  "description": "Thrust right (+X)"},
    5: {"name": "up_right",   "vector": np.array([1.0, 1.0]),  "description": "Thrust up-right (+X, +Y)"},
    6: {"name": "up_left",    "vector": np.array([-1.0, 1.0]), "description": "Thrust up-left (-X, +Y)"},
    7: {"name": "down_right", "vector": np.array([1.0, -1.0]), "description": "Thrust down-right (+X, -Y)"},
    8: {"name": "down_left",  "vector": np.array([-1.0, -1.0]),"description": "Thrust down-left (-X, -Y)"},
}

# Reverse lookup: name -> id
NAME_TO_ID = {v["name"]: k for k, v in ACTION_DEFINITIONS.items()}


class ActionMapper:
    """
    Maps between action IDs, names, and thrust vectors.
    
    Provides a unified interface for the RL agent, verifier,
    and planner to work with the discrete action space.
    """
    
    @staticmethod
    def get_action_name(action_id: int) -> str:
        """Get human-readable name for an action ID."""
        if action_id in ACTION_DEFINITIONS:
            return ACTION_DEFINITIONS[action_id]["name"]
        return f"unknown_{action_id}"
    
    @staticmethod
    def get_action_vector(action_id: int) -> np.ndarray:
        """Get thrust vector for an action ID."""
        if action_id in ACTION_DEFINITIONS:
            return ACTION_DEFINITIONS[action_id]["vector"].copy()
        return np.array([0.0, 0.0])
    
    @staticmethod
    def get_action_description(action_id: int) -> str:
        """Get description for an action ID."""
        if action_id in ACTION_DEFINITIONS:
            return ACTION_DEFINITIONS[action_id]["description"]
        return "Unknown action"
    
    @staticmethod
    def get_action_id(name: str) -> int:
        """Get action ID from name."""
        return NAME_TO_ID.get(name, 0)
    
    @staticmethod
    def get_num_actions() -> int:
        """Return total number of discrete actions."""
        return len(ACTION_DEFINITIONS)
    
    @staticmethod
    def get_all_action_ids() -> List[int]:
        """Return list of all action IDs."""
        return list(ACTION_DEFINITIONS.keys())
    
    @staticmethod
    def get_all_action_names() -> List[str]:
        """Return list of all action names."""
        return [v["name"] for v in ACTION_DEFINITIONS.values()]
    
    @staticmethod
    def get_directional_actions() -> List[int]:
        """Return action IDs for directional (non-hover) actions."""
        return [aid for aid in ACTION_DEFINITIONS if aid != 0]
    
    @staticmethod
    def format_action(action_id: int) -> str:
        """Format an action for display."""
        name = ActionMapper.get_action_name(action_id)
        vec = ActionMapper.get_action_vector(action_id)
        return f"[{action_id}] {name} (thrust: [{vec[0]:.1f}, {vec[1]:.1f}])"
    
    @staticmethod
    def print_action_space() -> None:
        """Print the complete action space."""
        print("\n╔══════════════════════════════════════════════════╗")
        print("║         SPACECRAFT ACTION SPACE                  ║")
        print("╠══════════════════════════════════════════════════╣")
        for aid, info in ACTION_DEFINITIONS.items():
            vec = info["vector"]
            print(f"║  [{aid}] {info['name']:10s}  thrust=[{vec[0]:+5.1f},{vec[1]:+5.1f}]  {info['description']}")
        print("╚══════════════════════════════════════════════════╝\n")
