"""Tests for Collision Checking."""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verifier.collision_checker import CollisionChecker
from environment.physics_engine import PhysicsEngine


class TestCollisionDetection(unittest.TestCase):
    """Test collision detection scenarios."""

    def setUp(self):
        self.checker = CollisionChecker(safety_radius=1.5, collision_radius=0.3, prediction_horizon=5)

    def test_direct_collision(self):
        """Spacecraft position coincides with debris."""
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), [np.array([5.0, 5.0])]
        )
        self.assertTrue(is_col)
        self.assertAlmostEqual(dist, 0.0, places=1)

    def test_near_miss_within_safety_radius(self):
        """Spacecraft within safety radius but not collision radius."""
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), [np.array([6.0, 5.0])]
        )
        # Distance = 1.0 > collision_radius=0.3, so not a direct collision
        self.assertFalse(is_col)
        self.assertAlmostEqual(dist, 1.0, places=1)

    def test_near_miss_is_safety_violation(self):
        """Within safety radius triggers safety violation even if not collision."""
        is_unsafe, did, dist = self.checker.check_safety_violation(
            np.array([5.0, 5.0]), [np.array([6.0, 5.0])]
        )
        # Distance = 1.0 < safety_radius=1.5, so it IS a safety violation
        self.assertTrue(is_unsafe)

    def test_safe_distance(self):
        """Spacecraft well outside safety radius."""
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), [np.array([9.0, 9.0])]
        )
        self.assertFalse(is_col)
        self.assertGreater(dist, 1.5)

    def test_multiple_debris_nearest_collision(self):
        """Multiple debris objects; nearest triggers collision."""
        # First debris at distance 0.2 (< collision_radius=0.3) => collision
        debris = [np.array([5.2, 5.0]), np.array([8.0, 8.0])]
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), debris
        )
        self.assertTrue(is_col)
        self.assertEqual(did, 0)

    def test_multiple_debris_second_nearest(self):
        """Second debris is closer but not within collision radius."""
        debris = [np.array([8.0, 8.0]), np.array([5.2, 5.0])]
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), debris
        )
        self.assertTrue(is_col)
        self.assertEqual(did, 1)  # Second debris is nearest and within collision radius

    def test_predicted_collision(self):
        """Predicted trajectory collision detection."""
        sc_positions = [np.array([5.0, 5.0]), np.array([5.5, 5.5])]
        debris_positions = [[np.array([6.0, 6.0])], [np.array([6.0, 6.0])]]

        detected, step, did, dist = self.checker.check_predicted_collision(
            sc_positions, debris_positions
        )
        # Distance from (5,5) to (6,6) = sqrt(2) ≈ 1.414 < safety_radius=1.5
        self.assertTrue(detected)

    def test_predicted_no_collision(self):
        """Predicted trajectory with no collision."""
        sc_positions = [np.array([1.0, 1.0]), np.array([1.5, 1.5])]
        debris_positions = [[np.array([9.0, 9.0])], [np.array([9.0, 9.0])]]

        detected, step, did, dist = self.checker.check_predicted_collision(
            sc_positions, debris_positions
        )
        self.assertFalse(detected)

    def test_risk_map(self):
        """Per-debris risk score mapping."""
        debris = [np.array([5.5, 5.0]), np.array([9.0, 9.0])]
        risk_map = self.checker.get_debris_risk_map(
            np.array([5.0, 5.0]), debris
        )
        self.assertIn(0, risk_map)
        self.assertIn(1, risk_map)
        self.assertGreater(risk_map[0], risk_map[1])

    def test_risk_map_all_safe(self):
        """All debris far away => all zero risk."""
        debris = [np.array([9.0, 9.0])]
        risk_map = self.checker.get_debris_risk_map(
            np.array([1.0, 1.0]), debris
        )
        self.assertEqual(risk_map[0], 0.0)

    def test_risk_map_direct_collision(self):
        """Direct overlap => risk = 1.0."""
        debris = [np.array([5.0, 5.0])]
        risk_map = self.checker.get_debris_risk_map(
            np.array([5.0, 5.0]), debris
        )
        self.assertEqual(risk_map[0], 1.0)


class TestPredictedDebrisPositions(unittest.TestCase):
    """Test debris position prediction."""

    def setUp(self):
        self.physics = PhysicsEngine(world_width=10.0, world_height=10.0)

    def test_linear_prediction(self):
        """Debris moving in straight line."""
        predictions = self.physics.predict_debris_positions(
            [np.array([5.0, 5.0])],
            [np.array([0.5, 0.0])],
            steps=3
        )
        self.assertEqual(len(predictions), 3)
        self.assertAlmostEqual(predictions[0][0][0], 5.5, places=1)

    def test_bounce_prediction(self):
        """Debris bouncing off wall."""
        predictions = self.physics.predict_debris_positions(
            [np.array([9.8, 5.0])],
            [np.array([0.5, 0.0])],
            steps=3
        )
        # Should bounce (position clipped to world bounds)
        self.assertLessEqual(predictions[0][0][0], 10.0)

    def test_multi_step_prediction_count(self):
        """Correct number of prediction steps."""
        predictions = self.physics.predict_debris_positions(
            [np.array([5.0, 5.0])],
            [np.array([0.1, 0.0])],
            steps=5
        )
        self.assertEqual(len(predictions), 5)
        for step_preds in predictions:
            self.assertEqual(len(step_preds), 1)  # One debris object

    def test_multi_debris_prediction(self):
        """Multiple debris predicted simultaneously."""
        predictions = self.physics.predict_debris_positions(
            [np.array([5.0, 5.0]), np.array([3.0, 3.0])],
            [np.array([0.1, 0.0]), np.array([0.0, 0.1])],
            steps=2
        )
        self.assertEqual(len(predictions), 2)
        for step_preds in predictions:
            self.assertEqual(len(step_preds), 2)  # Two debris objects


if __name__ == "__main__":
    unittest.main()
