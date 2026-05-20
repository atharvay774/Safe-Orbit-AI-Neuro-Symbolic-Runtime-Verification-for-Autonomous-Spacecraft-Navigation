"""Tests for the Environment module."""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.spacecraft_env import SpacecraftEnv
from environment.physics_engine import PhysicsEngine
from environment.debris_generator import DebrisGenerator
from environment.world_state import WorldState


class TestPhysicsEngine(unittest.TestCase):
    """Test physics engine."""

    def setUp(self):
        self.physics = PhysicsEngine(max_speed=2.0, dt=1.0)

    def test_action_names(self):
        self.assertEqual(PhysicsEngine.get_action_name(0), "hover")
        self.assertEqual(PhysicsEngine.get_action_name(4), "right")
        self.assertEqual(PhysicsEngine.get_action_name(5), "up_right")

    def test_action_vectors(self):
        vec = PhysicsEngine.get_action_vector(0)
        np.testing.assert_array_equal(vec, [0.0, 0.0])
        vec4 = PhysicsEngine.get_action_vector(4)
        np.testing.assert_array_equal(vec4, [1.0, 0.0])

    def test_apply_action_right(self):
        pos, vel = self.physics.apply_action(
            np.array([5.0, 5.0]), np.array([0.0, 0.0]), 4
        )
        self.assertAlmostEqual(pos[0], 6.0, places=1)
        self.assertAlmostEqual(vel[0], 1.0, places=1)

    def test_hover_no_change(self):
        pos, vel = self.physics.apply_action(
            np.array([5.0, 5.0]), np.array([0.0, 0.0]), 0
        )
        self.assertAlmostEqual(pos[0], 5.0, places=1)
        self.assertAlmostEqual(vel[0], 0.0, places=1)

    def test_velocity_clamping(self):
        pos, vel = self.physics.apply_action(
            np.array([5.0, 5.0]), np.array([1.9, 0.0]), 4
        )
        speed = np.linalg.norm(vel)
        self.assertLessEqual(speed, 2.0)

    def test_in_bounds(self):
        self.assertTrue(self.physics.is_in_bounds(np.array([5.0, 5.0])))
        self.assertFalse(self.physics.is_in_bounds(np.array([-1.0, 5.0])))

    def test_in_bounds_with_margin(self):
        self.assertTrue(self.physics.is_in_bounds(np.array([0.5, 5.0]), margin=0.5))
        self.assertFalse(self.physics.is_in_bounds(np.array([0.4, 5.0]), margin=0.5))

    def test_debris_bounce(self):
        pos, vel = self.physics.move_debris(
            np.array([9.8, 5.0]), np.array([0.5, 0.0])
        )
        self.assertLess(vel[0], 0.5)  # Velocity reversed

    def test_debris_bounce_y(self):
        pos, vel = self.physics.move_debris(
            np.array([5.0, 0.1]), np.array([0.0, -0.3])
        )
        self.assertGreater(vel[1], -0.3)  # Y velocity reversed

    def test_num_actions(self):
        self.assertEqual(PhysicsEngine.get_num_actions(), 9)

    def test_get_all_action_ids(self):
        ids = PhysicsEngine.get_all_action_ids()
        self.assertEqual(len(ids), 9)
        self.assertEqual(ids, list(range(9)))

    def test_predict_state(self):
        pos, vel = self.physics.predict_state(
            np.array([5.0, 5.0]), np.array([0.0, 0.0]), 4
        )
        self.assertAlmostEqual(pos[0], 6.0, places=1)

    def test_predict_trajectory(self):
        trajectory = self.physics.predict_trajectory(
            np.array([5.0, 5.0]), np.array([0.0, 0.0]),
            action_sequence=[4, 4]
        )
        self.assertEqual(len(trajectory), 2)
        # After two right actions: pos should advance
        self.assertGreater(trajectory[1][0][0], trajectory[0][0][0])

    def test_distance_between(self):
        dist = self.physics.distance_between(
            np.array([0.0, 0.0]), np.array([3.0, 4.0])
        )
        self.assertAlmostEqual(dist, 5.0, places=1)

    def test_unknown_action(self):
        name = PhysicsEngine.get_action_name(99)
        self.assertIn("unknown", name)
        vec = PhysicsEngine.get_action_vector(99)
        np.testing.assert_array_equal(vec, [0.0, 0.0])


class TestDebrisGenerator(unittest.TestCase):
    """Test debris generation."""

    def test_random_generation(self):
        gen = DebrisGenerator(seed=42)
        debris = gen.generate_random(3)
        self.assertEqual(len(debris), 3)
        for d in debris:
            self.assertIn("id", d)
            self.assertIn("position", d)
            self.assertIn("velocity", d)

    def test_random_generation_positions_in_bounds(self):
        gen = DebrisGenerator(world_width=10.0, world_height=10.0, seed=42)
        debris = gen.generate_random(5)
        for d in debris:
            self.assertGreaterEqual(d["position"][0], 0.0)
            self.assertLessEqual(d["position"][0], 10.0)
            self.assertGreaterEqual(d["position"][1], 0.0)
            self.assertLessEqual(d["position"][1], 10.0)

    def test_predefined_generation(self):
        gen = DebrisGenerator()
        debris = gen.generate_predefined([
            {"position": [5.0, 5.0], "velocity": [0.2, 0.1]},
            {"position": [3.0, 7.0], "velocity": [-0.1, 0.3]}
        ])
        self.assertEqual(len(debris), 2)
        np.testing.assert_array_almost_equal(debris[0]["position"], [5.0, 5.0])

    def test_predefined_generation_ids(self):
        gen = DebrisGenerator()
        debris = gen.generate_predefined([
            {"position": [5.0, 5.0], "velocity": [0.2, 0.1]},
            {"position": [3.0, 7.0], "velocity": [-0.1, 0.3]}
        ])
        self.assertEqual(debris[0]["id"], 0)
        self.assertEqual(debris[1]["id"], 1)

    def test_random_generation_reproducible(self):
        gen1 = DebrisGenerator(seed=123)
        gen2 = DebrisGenerator(seed=123)
        d1 = gen1.generate_random(3)
        d2 = gen2.generate_random(3)
        for i in range(3):
            np.testing.assert_array_almost_equal(d1[i]["position"], d2[i]["position"])


class TestWorldState(unittest.TestCase):
    """Test world state management."""

    def test_initialization(self):
        ws = WorldState(
            spacecraft_pos=np.array([1.0, 1.0]),
            target_pos=np.array([9.0, 9.0])
        )
        self.assertFalse(ws.is_target_reached())
        self.assertAlmostEqual(ws.distance_to_target(), np.sqrt(128), places=1)

    def test_target_reached(self):
        ws = WorldState(
            spacecraft_pos=np.array([8.9, 8.9]),
            target_pos=np.array([9.0, 9.0]),
            target_tolerance=0.5
        )
        self.assertTrue(ws.is_target_reached())

    def test_add_debris(self):
        ws = WorldState()
        ws.add_debris(0, np.array([5.0, 5.0]), np.array([0.1, 0.0]))
        self.assertEqual(len(ws.debris_list), 1)

    def test_add_multiple_debris(self):
        ws = WorldState()
        for i in range(5):
            ws.add_debris(i, np.array([float(i), float(i)]), np.array([0.1, 0.0]))
        self.assertEqual(len(ws.debris_list), 5)

    def test_observation_shape(self):
        ws = WorldState(
            spacecraft_pos=np.array([1.0, 1.0]),
            target_pos=np.array([9.0, 9.0])
        )
        for i in range(5):
            ws.add_debris(i, np.array([float(i), float(i)]), np.array([0.1, 0.0]))
        obs = ws.get_observation()
        self.assertEqual(len(obs), 32)

    def test_observation_dtype(self):
        ws = WorldState(
            spacecraft_pos=np.array([1.0, 1.0]),
            target_pos=np.array([9.0, 9.0])
        )
        obs = ws.get_observation()
        self.assertEqual(obs.dtype, np.float32)

    def test_min_distance_to_debris(self):
        ws = WorldState(spacecraft_pos=np.array([5.0, 5.0]))
        ws.add_debris(0, np.array([6.0, 5.0]), np.array([0.0, 0.0]))
        ws.add_debris(1, np.array([3.0, 5.0]), np.array([0.0, 0.0]))
        self.assertAlmostEqual(ws.min_distance_to_debris(), 1.0, places=1)

    def test_min_distance_no_debris(self):
        ws = WorldState(spacecraft_pos=np.array([5.0, 5.0]))
        self.assertEqual(ws.min_distance_to_debris(), float('inf'))

    def test_update_spacecraft(self):
        ws = WorldState(spacecraft_pos=np.array([1.0, 1.0]))
        ws.update_spacecraft(np.array([2.0, 2.0]), np.array([1.0, 1.0]))
        np.testing.assert_array_almost_equal(ws.spacecraft.position, [2.0, 2.0])
        np.testing.assert_array_almost_equal(ws.spacecraft.velocity, [1.0, 1.0])

    def test_get_debris_positions(self):
        ws = WorldState()
        ws.add_debris(0, np.array([5.0, 5.0]), np.array([0.1, 0.0]))
        ws.add_debris(1, np.array([3.0, 7.0]), np.array([0.0, 0.1]))
        positions = ws.get_debris_positions()
        self.assertEqual(len(positions), 2)
        np.testing.assert_array_almost_equal(positions[0], [5.0, 5.0])

    def test_nearest_debris_id(self):
        ws = WorldState(spacecraft_pos=np.array([5.0, 5.0]))
        ws.add_debris(0, np.array([9.0, 9.0]), np.array([0.0, 0.0]))
        ws.add_debris(1, np.array([5.5, 5.0]), np.array([0.0, 0.0]))
        self.assertEqual(ws.nearest_debris_id(), 1)


class TestSpacecraftEnv(unittest.TestCase):
    """Test the Gymnasium environment."""

    def test_reset(self):
        env = SpacecraftEnv()
        obs, info = env.reset(seed=42)
        self.assertEqual(len(obs), 32)
        self.assertIn("step", info)

    def test_step(self):
        env = SpacecraftEnv()
        obs, info = env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(4)  # right
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertEqual(len(obs), 32)

    def test_all_actions_valid(self):
        env = SpacecraftEnv()
        env.reset(seed=42)
        for action in range(9):
            env.reset(seed=42)
            obs, reward, term, trunc, info = env.step(action)
            self.assertEqual(len(obs), 32)

    def test_verifier_state(self):
        env = SpacecraftEnv()
        env.reset(seed=42)
        state = env.get_state_for_verifier()
        self.assertIn("spacecraft_position", state)
        self.assertIn("debris_positions", state)

    def test_verifier_state_keys(self):
        env = SpacecraftEnv()
        env.reset(seed=42)
        state = env.get_state_for_verifier()
        self.assertIn("spacecraft_velocity", state)
        self.assertIn("debris_velocities", state)
        self.assertIn("target_position", state)
        self.assertIn("world_bounds", state)
        self.assertIn("safety_radius", state)

    def test_episode_termination_on_max_steps(self):
        env = SpacecraftEnv()
        env.reset(seed=42)
        # Override max_steps to speed up test
        env.max_steps = 5
        for _ in range(6):
            obs, reward, term, trunc, info = env.step(0)
        self.assertTrue(trunc or term)

    def test_render_ascii(self):
        env = SpacecraftEnv()
        env.reset(seed=42)
        env.render_mode = "ascii"
        output = env.render()
        self.assertIsInstance(output, str)
        self.assertIn("Step:", output)

    def test_close(self):
        env = SpacecraftEnv()
        env.close()  # Should not raise


if __name__ == "__main__":
    unittest.main()
