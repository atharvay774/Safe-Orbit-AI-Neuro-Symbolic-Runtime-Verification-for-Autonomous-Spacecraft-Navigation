"""
Escape Policy for Neuro-Symbolic Spacecraft Navigation.

Intelligent escape mode that activates when the spacecraft is trapped
or in repeated unsafe states. Temporarily overrides the RL policy
to move the spacecraft toward a safer region.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from environment.physics_engine import PhysicsEngine
from verifier.runtime_verifier import RuntimeVerifier


class EscapePolicy:
    """
    Emergency escape policy for trapped spacecraft.
    
    When the trap detector identifies that the spacecraft is stuck
    in a cycle of unsafe states, this policy temporarily takes over
    from the RL agent to navigate toward safety.
    
    Escape strategies:
    1. Move toward the safest region (farthest from debris and boundaries)
    2. Reduce velocity to minimize risk
    3. Navigate around obstacles
    """
    
    def __init__(
        self,
        runtime_verifier: RuntimeVerifier,
        world_bounds: np.ndarray = None,
        escape_speed_factor: float = 0.5,
        escape_duration: int = 5,
        safe_margin: float = 2.0
    ):
        self.verifier = runtime_verifier
        self.world_bounds = world_bounds if world_bounds is not None else np.array([10.0, 10.0])
        self.escape_speed_factor = escape_speed_factor
        self.escape_duration = escape_duration
        self.safe_margin = safe_margin
        
        # Internal state
        self._escape_active = False
        self._escape_steps_remaining = 0
        self._escape_target: Optional[np.ndarray] = None
    
    @property
    def is_active(self) -> bool:
        """Whether escape mode is currently active."""
        return self._escape_active
    
    def activate(self) -> None:
        """Activate escape mode."""
        self._escape_active = True
        self._escape_steps_remaining = self.escape_duration
    
    def deactivate(self) -> None:
        """Deactivate escape mode."""
        self._escape_active = False
        self._escape_steps_remaining = 0
        self._escape_target = None
    
    def compute_escape_action(
        self,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        debris_positions: List[np.ndarray],
        debris_velocities: Optional[List[np.ndarray]] = None
    ) -> int:
        """
        Compute the best escape action.
        
        Strategy: Find the safest region (center of largest gap between
        debris and boundaries) and move toward it.
        
        Args:
            current_position: Current spacecraft position
            current_velocity: Current spacecraft velocity
            debris_positions: Current debris positions
            debris_velocities: Current debris velocities
            
        Returns:
            Action ID for escape maneuver
        """
        if self._escape_steps_remaining <= 0:
            self.deactivate()
            return 0  # Hover if escape duration expired
        
        self._escape_steps_remaining -= 1
        
        # Find safest direction
        if self._escape_target is None:
            self._escape_target = self._find_safest_region(
                current_position, debris_positions
            )
        
        # Get direction to escape target
        direction = self._escape_target - current_position
        dist = np.linalg.norm(direction)
        
        if dist < 0.5:
            # Close enough to escape target, deactivate
            self.deactivate()
            return 0  # Hover
        
        # Normalize direction
        direction = direction / dist
        
        # Find action closest to escape direction
        best_action = 0
        best_alignment = -1.0
        
        for action_id in PhysicsEngine.get_all_action_ids():
            if action_id == 0:  # Skip hover during escape
                continue
            action_vec = PhysicsEngine.get_action_vector(action_id)
            action_norm = action_vec / (np.linalg.norm(action_vec) + 1e-8)
            alignment = float(np.dot(action_norm, direction))
            
            if alignment > best_alignment:
                # Verify this escape action is safe
                result = self.verifier.verify_action(
                    action_id=action_id,
                    spacecraft_position=current_position,
                    spacecraft_velocity=current_velocity,
                    debris_positions=debris_positions,
                    debris_velocities=debris_velocities
                )
                if result.approved:
                    best_alignment = alignment
                    best_action = action_id
        
        # If no safe directional action found, hover
        if best_action == 0:
            # Try hover
            hover_result = self.verifier.verify_action(
                action_id=0,
                spacecraft_position=current_position,
                spacecraft_velocity=current_velocity,
                debris_positions=debris_positions,
                debris_velocities=debris_velocities
            )
            if hover_result.approved:
                best_action = 0
        
        if self._escape_steps_remaining <= 0:
            self.deactivate()
        
        return best_action
    
    def _find_safest_region(
        self,
        current_position: np.ndarray,
        debris_positions: List[np.ndarray]
    ) -> np.ndarray:
        """
        Find the safest region in the world (farthest from all hazards).
        
        Uses a grid-based approach to find the position with maximum
        minimum distance to all debris and boundaries.
        """
        best_pos = current_position.copy()
        best_min_dist = 0.0
        
        # Sample grid points
        grid_step = 1.0
        for x in np.arange(self.safe_margin, self.world_bounds[0] - self.safe_margin, grid_step):
            for y in np.arange(self.safe_margin, self.world_bounds[1] - self.safe_margin, grid_step):
                candidate = np.array([x, y])
                
                # Minimum distance to debris
                min_debris_dist = float('inf')
                for dpos in debris_positions:
                    d = float(np.linalg.norm(candidate - dpos))
                    min_debris_dist = min(min_debris_dist, d)
                
                # Minimum distance to boundaries
                min_boundary_dist = min(
                    candidate[0],
                    candidate[1],
                    self.world_bounds[0] - candidate[0],
                    self.world_bounds[1] - candidate[1]
                )
                
                # Combined safety score
                combined_dist = min(min_debris_dist, min_boundary_dist)
                
                if combined_dist > best_min_dist:
                    best_min_dist = combined_dist
                    best_pos = candidate.copy()
        
        return best_pos
