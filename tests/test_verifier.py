"""Tests for the Runtime Verifier module."""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verifier.runtime_verifier import RuntimeVerifier
from verifier.safety_rules import SafetyRules, RuleSeverity
from verifier.collision_checker import CollisionChecker
from verifier.constraint_engine import ConstraintEngine
from verifier.trap_detector import TrapDetector
from environment.physics_engine import PhysicsEngine


class TestCollisionChecker(unittest.TestCase):
    """Test collision checking functionality."""

    def setUp(self):
        self.checker = CollisionChecker(safety_radius=1.5, collision_radius=0.3)

    def test_no_debris_safe(self):
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), []
        )
        self.assertFalse(is_col)
        self.assertIsNone(did)
        self.assertEqual(dist, float('inf'))

    def test_far_debris_no_collision(self):
        is_col, did, dist = self.checker.check_collision(
            np.array([1.0, 1.0]), [np.array([8.0, 8.0])]
        )
        self.assertFalse(is_col)
        self.assertGreater(dist, 1.5)

    def test_close_debris_collision(self):
        # Debris at distance ~0.28 which is < collision_radius=0.3
        is_col, did, dist = self.checker.check_collision(
            np.array([5.0, 5.0]), [np.array([5.2, 5.2])]
        )
        self.assertTrue(is_col)
        self.assertLess(dist, 0.3)

    def test_safety_violation(self):
        unsafe, did, dist = self.checker.check_safety_violation(
            np.array([5.0, 5.0]), [np.array([5.5, 5.5])]
        )
        self.assertTrue(unsafe)

    def test_no_safety_violation_far_debris(self):
        unsafe, did, dist = self.checker.check_safety_violation(
            np.array([5.0, 5.0]), [np.array([8.0, 8.0])]
        )
        self.assertFalse(unsafe)

    def test_risk_score(self):
        score = self.checker.compute_risk_score(
            np.array([5.0, 5.0]), [np.array([5.5, 5.5])]
        )
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_no_debris_zero_risk(self):
        score = self.checker.compute_risk_score(
            np.array([5.0, 5.0]), []
        )
        self.assertEqual(score, 0.0)

    def test_collision_risk_score_is_one(self):
        # Position exactly at debris -> risk = 1.0
        score = self.checker.compute_risk_score(
            np.array([5.0, 5.0]), [np.array([5.0, 5.0])]
        )
        self.assertEqual(score, 1.0)

    def test_far_debris_zero_risk(self):
        score = self.checker.compute_risk_score(
            np.array([5.0, 5.0]), [np.array([9.0, 9.0])]
        )
        self.assertEqual(score, 0.0)


class TestSafetyRules(unittest.TestCase):
    """Test safety rules evaluation."""

    def setUp(self):
        self.rules = SafetyRules(
            safety_radius=1.5, max_speed=2.0,
            max_acceleration=1.5, boundary_margin=0.5,
            world_bounds=np.array([10.0, 10.0])
        )

    def test_safe_action_no_violations(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.5, 0.5]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=4,
            debris_positions=[np.array([9.0, 9.0])]
        )
        self.assertFalse(self.rules.has_critical_violation(violations))

    def test_collision_violation(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.5, 0.5]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=4,
            debris_positions=[np.array([5.2, 5.2])]
        )
        self.assertTrue(self.rules.has_critical_violation(violations))

    def test_velocity_violation(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([2.5, 2.5]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=5,
            debris_positions=[]
        )
        vel_violations = [v for v in violations if v.rule_name == "velocity_check" and v.violated]
        self.assertTrue(len(vel_violations) > 0)

    def test_boundary_violation(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([-0.5, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=3,
            debris_positions=[]
        )
        bnd_violations = [v for v in violations if v.rule_name == "boundary_check" and v.violated]
        self.assertTrue(len(bnd_violations) > 0)

    def test_acceleration_violation(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([2.0, 2.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=5,
            debris_positions=[]
        )
        accel_violations = [v for v in violations if v.rule_name == "acceleration_check" and v.violated]
        self.assertTrue(len(accel_violations) > 0)

    def test_trap_check_rejection_loop(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=0,
            debris_positions=[],
            rejection_count=5
        )
        trap_violations = [v for v in violations if v.rule_name == "trap_check" and v.violated]
        self.assertTrue(len(trap_violations) > 0)

    def test_no_debris_collision_check_passes(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=0,
            debris_positions=[]
        )
        col_violations = [v for v in violations if v.rule_name == "collision_check" and v.violated]
        self.assertEqual(len(col_violations), 0)

    def test_has_any_violation(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([-0.5, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=3,
            debris_positions=[]
        )
        self.assertTrue(self.rules.has_any_violation(violations))

    def test_get_violated_rules(self):
        violations = self.rules.evaluate_all(
            predicted_position=np.array([-0.5, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            current_velocity=np.array([0.0, 0.0]),
            action_id=3,
            debris_positions=[]
        )
        violated = self.rules.get_violated_rules(violations)
        self.assertTrue(len(violated) > 0)
        for v in violated:
            self.assertTrue(v.violated)


class TestRuntimeVerifier(unittest.TestCase):
    """Test the main runtime verifier."""

    def setUp(self):
        self.verifier = RuntimeVerifier(
            safety_radius=1.5, max_speed=2.0,
            max_acceleration=1.5, boundary_margin=0.5,
            world_bounds=np.array([10.0, 10.0]),
            verbose=False
        )

    def test_approve_safe_action(self):
        result = self.verifier.verify_action(
            action_id=4,
            spacecraft_position=np.array([5.0, 5.0]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([1.0, 1.0])]
        )
        self.assertTrue(result.approved)

    def test_reject_unsafe_collision(self):
        result = self.verifier.verify_action(
            action_id=5,
            spacecraft_position=np.array([4.5, 4.5]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[np.array([5.0, 5.0])]
        )
        self.assertFalse(result.approved)

    def test_reject_boundary_violation(self):
        result = self.verifier.verify_action(
            action_id=3,
            spacecraft_position=np.array([0.3, 5.0]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[]
        )
        self.assertFalse(result.approved)

    def test_statistics(self):
        self.verifier.verify_action(4, np.array([5.0, 5.0]), np.array([0.0, 0.0]), [])
        stats = self.verifier.get_statistics()
        self.assertIn("total_verifications", stats)
        self.assertEqual(stats["total_verifications"], 1)

    def test_rejection_count_increments(self):
        # First rejection
        self.verifier.verify_action(
            5, np.array([4.5, 4.5]), np.array([0.0, 0.0]),
            [np.array([5.0, 5.0])]
        )
        stats = self.verifier.get_statistics()
        self.assertEqual(stats["total_rejections"], 1)
        self.assertEqual(stats["consecutive_rejections"], 1)

    def test_consecutive_rejections_reset_on_approval(self):
        # Reject then approve
        self.verifier.verify_action(
            5, np.array([4.5, 4.5]), np.array([0.0, 0.0]),
            [np.array([5.0, 5.0])]
        )
        self.verifier.verify_action(
            0, np.array([5.0, 5.0]), np.array([0.0, 0.0]),
            []
        )
        stats = self.verifier.get_statistics()
        self.assertEqual(stats["consecutive_rejections"], 0)

    def test_verify_and_predict(self):
        result, pred_pos, pred_vel = self.verifier.verify_and_predict(
            action_id=4,
            spacecraft_position=np.array([5.0, 5.0]),
            spacecraft_velocity=np.array([0.0, 0.0]),
            debris_positions=[]
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(pred_pos[0], 6.0, places=1)

    def test_reset(self):
        self.verifier.verify_action(
            5, np.array([4.5, 4.5]), np.array([0.0, 0.0]),
            [np.array([5.0, 5.0])]
        )
        self.verifier.reset()
        stats = self.verifier.get_statistics()
        self.assertEqual(stats["consecutive_rejections"], 0)
        self.assertFalse(stats["escape_mode_active"])


class TestTrapDetector(unittest.TestCase):
    """Test trap detection."""

    def setUp(self):
        self.detector = TrapDetector(rejection_threshold=5)

    def test_no_trap_initially(self):
        result = self.detector.detect()
        self.assertFalse(result.is_trapped)

    def test_rejection_loop_trap(self):
        for _ in range(6):
            self.detector.update(np.array([5.0, 5.0]), was_rejected=True)
        result = self.detector.detect()
        self.assertTrue(result.is_trapped)
        self.assertEqual(result.trap_type, "rejection_loop")

    def test_no_trap_below_threshold(self):
        for _ in range(4):
            self.detector.update(np.array([5.0, 5.0]), was_rejected=True)
        result = self.detector.detect()
        self.assertFalse(result.is_trapped)

    def test_reset(self):
        self.detector.update(np.array([5.0, 5.0]), was_rejected=True)
        self.detector.reset()
        self.assertEqual(self.detector.rejection_count, 0)

    def test_rejection_count_resets_on_non_rejection(self):
        self.detector.update(np.array([5.0, 5.0]), was_rejected=True)
        self.detector.update(np.array([5.0, 5.0]), was_rejected=True)
        self.assertEqual(self.detector.rejection_count, 2)
        self.detector.update(np.array([5.0, 5.0]), was_rejected=False)
        self.assertEqual(self.detector.rejection_count, 0)


if __name__ == "__main__":
    unittest.main()
