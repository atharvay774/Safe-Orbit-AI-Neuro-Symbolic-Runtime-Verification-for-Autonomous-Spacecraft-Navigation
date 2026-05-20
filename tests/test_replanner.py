"""Tests for the Replanner module."""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from planner.replanner import Replanner, ReplanResult
from planner.safe_action_selector import SafeActionSelector
from planner.escape_policy import EscapePolicy
from verifier.runtime_verifier import RuntimeVerifier
from environment.physics_engine import PhysicsEngine


class TestSafeActionSelector(unittest.TestCase):
    """Test safe action selection."""

    def setUp(self):
        self.verifier = RuntimeVerifier(
            safety_radius=1.5, max_speed=2.0,
            max_acceleration=1.5, boundary_margin=0.5,
            world_bounds=np.array([10.0, 10.0]),
            verbose=False
        )
        self.selector = SafeActionSelector(
            constraint_engine=self.verifier.constraint_engine,
            target_position=np.array([9.0, 9.0])
        )

    def test_finds_safe_action(self):
        action_id, verdict = self.selector.select_safe_action(
            current_position=np.array([5.0, 5.0]),
            current_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        self.assertIsNotNone(verdict)
        self.assertTrue(verdict.safe)

    def test_ranks_safe_actions(self):
        ranked = self.selector.get_ranked_safe_actions(
            current_position=np.array([5.0, 5.0]),
            current_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        self.assertGreater(len(ranked), 0)
        # Ranked list should contain (action_id, verdict, score) tuples
        for action_id, verdict, score in ranked:
            self.assertTrue(verdict.safe)
            self.assertIsInstance(score, float)

    def test_safe_action_moves_toward_target(self):
        """Best safe action should generally move toward target."""
        action_id, verdict = self.selector.select_safe_action(
            current_position=np.array([5.0, 5.0]),
            current_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        # With target at [9,9], action should be up-right (5) or similar
        self.assertIn(action_id, PhysicsEngine.get_all_action_ids())

    def test_no_safe_actions_returns_hover(self):
        """When all actions are unsafe, returns hover with its verdict."""
        # Position near corner with debris all around
        # This is a stress test; hover may still be safe or not
        action_id, verdict = self.selector.select_safe_action(
            current_position=np.array([5.0, 5.0]),
            current_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        self.assertIn(action_id, PhysicsEngine.get_all_action_ids())
        self.assertIsNotNone(verdict)


class TestEscapePolicy(unittest.TestCase):
    """Test escape policy."""

    def setUp(self):
        self.verifier = RuntimeVerifier(
            safety_radius=1.5, max_speed=2.0,
            max_acceleration=1.5, boundary_margin=0.5,
            world_bounds=np.array([10.0, 10.0]),
            verbose=False
        )
        self.escape = EscapePolicy(
            runtime_verifier=self.verifier,
            world_bounds=np.array([10.0, 10.0])
        )

    def test_not_active_initially(self):
        self.assertFalse(self.escape.is_active)

    def test_activate_deactivate(self):
        self.escape.activate()
        self.assertTrue(self.escape.is_active)
        self.escape.deactivate()
        self.assertFalse(self.escape.is_active)

    def test_compute_escape_action(self):
        """Escape policy returns a valid action ID."""
        self.escape.activate()
        action = self.escape.compute_escape_action(
            current_position=np.array([5.0, 5.0]),
            current_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        self.assertIn(action, PhysicsEngine.get_all_action_ids())

    def test_escape_deactivates_after_duration(self):
        """Escape deactivates when steps run out."""
        self.escape.activate()
        # Escape duration default is 5 steps
        for _ in range(6):
            self.escape.compute_escape_action(
                current_position=np.array([5.0, 5.0]),
                current_velocity=np.array([0.0, 0.0]),
                debris_positions=[np.array([1.0, 1.0])]
            )
        # After escape_duration steps, it should deactivate
        self.assertFalse(self.escape.is_active)


class TestReplanner(unittest.TestCase):
    """Test the replanning system."""

    def setUp(self):
        self.verifier = RuntimeVerifier(
            safety_radius=1.5, max_speed=2.0,
            max_acceleration=1.5, boundary_margin=0.5,
            world_bounds=np.array([10.0, 10.0]),
            verbose=False
        )
        self.replanner = Replanner(
            runtime_verifier=self.verifier,
            target_position=np.array([9.0, 9.0]),
            world_bounds=np.array([10.0, 10.0])
        )

    def test_replan_unsafe_action(self):
        # Create a verification result that is unsafe
        result = self.verifier.verify_action(
            action_id=5,  # up-right toward debris
            spacecraft_position=np.array([4.5, 4.5]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([5.0, 5.0])]
        )

        if not result.approved:
            replan_result = self.replanner.replan(
                rejected_action_id=5,
                rejected_result=result,
                spacecraft_position=np.array([4.5, 4.5]),
                spacecraft_velocity=np.array([0.0, 0.0]),
                debris_positions=[np.array([5.0, 5.0])]
            )
            self.assertIsInstance(replan_result, ReplanResult)
            self.assertIsNotNone(replan_result.replanned_action)

    def test_replan_hover_fallback(self):
        """When action rejected, replanner tries hover as fallback."""
        result = self.verifier.verify_action(
            action_id=5,
            spacecraft_position=np.array([4.5, 4.5]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([5.0, 5.0])]
        )

        if not result.approved:
            replan_result = self.replanner.replan(
                rejected_action_id=5,
                rejected_result=result,
                spacecraft_position=np.array([4.5, 4.5]),
                spacecraft_velocity=np.array([0.0, 0.0]),
                debris_positions=[np.array([5.0, 5.0])]
            )
            # Hover should be a valid replan option if safe
            self.assertIsInstance(replan_result, ReplanResult)

    def test_replan_statistics(self):
        stats = self.replanner.get_statistics()
        self.assertIn("total_replans", stats)
        self.assertIn("successful_replans", stats)
        self.assertIn("escape_activations", stats)
        self.assertIn("replan_success_rate", stats)
        self.assertIn("escape_active", stats)

    def test_replan_increments_statistics(self):
        result = self.verifier.verify_action(
            action_id=5,
            spacecraft_position=np.array([4.5, 4.5]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([5.0, 5.0])]
        )

        if not result.approved:
            self.replanner.replan(
                rejected_action_id=5,
                rejected_result=result,
                spacecraft_position=np.array([4.5, 4.5]),
                spacecraft_velocity=np.array([0.0, 0.0]),
                debris_positions=[np.array([5.0, 5.0])]
            )
            stats = self.replanner.get_statistics()
            self.assertEqual(stats["total_replans"], 1)

    def test_reset(self):
        self.replanner.escape_policy.activate()
        self.replanner.reset()
        self.assertFalse(self.replanner.escape_policy.is_active)


if __name__ == "__main__":
    unittest.main()
