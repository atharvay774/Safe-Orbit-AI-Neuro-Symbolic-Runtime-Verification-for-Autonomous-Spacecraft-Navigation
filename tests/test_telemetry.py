"""Tests for the Telemetry module."""

import unittest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telemetry.telemetry_logger import TelemetryLogger, StepRecord
from telemetry.mission_logger import MissionLogger
from telemetry.event_tracker import EventTracker, EventType


class TestEventTracker(unittest.TestCase):
    """Test event tracking."""

    def setUp(self):
        self.tracker = EventTracker()

    def test_record_event(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {"action": 5})
        self.assertEqual(self.tracker.count_events(EventType.ACTION_REJECTED), 1)

    def test_count_all_events(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ACTION_APPROVED, {})
        self.assertEqual(self.tracker.count_events(), 2)

    def test_count_by_type(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ACTION_REJECTED, {})
        self.tracker.record(3, EventType.ACTION_APPROVED, {})
        self.assertEqual(self.tracker.count_events(EventType.ACTION_REJECTED), 2)
        self.assertEqual(self.tracker.count_events(EventType.ACTION_APPROVED), 1)

    def test_summary(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ESCAPE_ACTIVATED, {})
        summary = self.tracker.get_summary()
        self.assertEqual(summary["total_rejections"], 1)
        self.assertEqual(summary["total_escape_activations"], 1)

    def test_summary_total_events(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ACTION_APPROVED, {})
        summary = self.tracker.get_summary()
        self.assertEqual(summary["total_events"], 2)

    def test_summary_events_by_type(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ACTION_REJECTED, {})
        summary = self.tracker.get_summary()
        self.assertIn("events_by_type", summary)
        self.assertEqual(summary["events_by_type"]["action_rejected"], 2)

    def test_reset(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.reset()
        self.assertEqual(self.tracker.count_events(), 0)

    def test_get_events(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {"action": 5})
        self.tracker.record(2, EventType.ACTION_APPROVED, {"action": 4})
        all_events = self.tracker.get_events()
        self.assertEqual(len(all_events), 2)
        rejected_events = self.tracker.get_events(EventType.ACTION_REJECTED)
        self.assertEqual(len(rejected_events), 1)

    def test_get_events_in_range(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(3, EventType.ACTION_APPROVED, {})
        self.tracker.record(5, EventType.ESCAPE_ACTIVATED, {})
        events = self.tracker.get_events_in_range(2, 4)
        self.assertEqual(len(events), 1)

    def test_get_intervention_events(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {})
        self.tracker.record(2, EventType.ACTION_APPROVED, {})
        self.tracker.record(3, EventType.ESCAPE_ACTIVATED, {})
        intervention_events = self.tracker.get_intervention_events()
        self.assertEqual(len(intervention_events), 2)

    def test_to_dict_list(self):
        self.tracker.record(1, EventType.ACTION_REJECTED, {"action": 5})
        dict_list = self.tracker.to_dict_list()
        self.assertEqual(len(dict_list), 1)
        self.assertIn("step", dict_list[0])
        self.assertIn("event_type", dict_list[0])
        self.assertEqual(dict_list[0]["event_type"], "action_rejected")


class TestTelemetryLogger(unittest.TestCase):
    """Test telemetry logging."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = TelemetryLogger(
            output_dir=self.temp_dir,
            console_output=False
        )

    def test_log_step(self):
        self.logger.log_step(
            step=1,
            position=np.array([5.0, 5.0]),
            velocity=np.array([1.0, 0.0]),
            proposed_action=4,
            predicted_position=np.array([6.0, 5.0]),
            predicted_velocity=np.array([1.0, 0.0]),
            verifier_approved=True,
            verifier_reason="All checks passed",
            risk_score=0.1,
            replanned=False,
            replanned_action=4,
            reward=5.0,
            mission_status="ACTIVE",
            escape_mode=False,
            intervention=False,
            min_debris_distance=3.0,
            distance_to_target=4.0
        )
        self.assertEqual(len(self.logger.records), 1)

    def test_log_step_record_fields(self):
        self.logger.log_step(
            step=1,
            position=np.array([5.0, 5.0]),
            velocity=np.array([1.0, 0.0]),
            proposed_action=4,
            predicted_position=np.array([6.0, 5.0]),
            predicted_velocity=np.array([1.0, 0.0]),
            verifier_approved=True,
            verifier_reason="All checks passed",
            risk_score=0.1,
            replanned=False,
            replanned_action=4,
            reward=5.0,
            mission_status="ACTIVE",
            escape_mode=False,
            intervention=False,
            min_debris_distance=3.0,
            distance_to_target=4.0
        )
        record = self.logger.records[0]
        self.assertEqual(record.step, 1)
        self.assertEqual(record.proposed_action, 4)
        self.assertAlmostEqual(record.risk_score, 0.1)
        self.assertEqual(record.verifier_verdict, "APPROVED")

    def test_log_rejected_step(self):
        self.logger.log_step(
            step=2,
            position=np.array([4.5, 4.5]),
            velocity=np.array([0.0, 0.0]),
            proposed_action=5,
            predicted_position=np.array([5.5, 5.5]),
            predicted_velocity=np.array([1.0, 1.0]),
            verifier_approved=False,
            verifier_reason="Collision risk",
            risk_score=0.8,
            replanned=True,
            replanned_action=0,
            reward=-1.0,
            mission_status="ACTIVE",
            escape_mode=False,
            intervention=True,
            min_debris_distance=0.5,
            distance_to_target=6.0
        )
        record = self.logger.records[0]
        self.assertEqual(record.verifier_verdict, "REJECTED")
        self.assertTrue(record.replanned)
        self.assertTrue(record.intervention)

    def test_save_logs(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        filepath = self.logger.save_logs("test_telemetry.json")
        self.assertTrue(os.path.exists(filepath))

    def test_save_logs_contains_records(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        import json
        filepath = self.logger.save_logs("test_telemetry_data.json")
        with open(filepath, "r") as f:
            data = json.load(f)
        self.assertIn("records", data)
        self.assertEqual(len(data["records"]), 1)

    def test_text_log(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        filepath = self.logger.save_text_log("test_log.txt")
        self.assertTrue(os.path.exists(filepath))

    def test_text_log_content(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        filepath = self.logger.save_text_log("test_log_content.txt")
        with open(filepath, "r") as f:
            content = f.read()
        self.assertIn("NEURO-SYMBOLIC SPACECRAFT MISSION LOG", content)
        self.assertIn("Step", content)

    def test_get_records(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        records = self.logger.get_records()
        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0], StepRecord)

    def test_reset(self):
        self.logger.log_step(
            step=1, position=np.array([5.0, 5.0]),
            velocity=np.array([0.0, 0.0]), proposed_action=0,
            predicted_position=np.array([5.0, 5.0]),
            predicted_velocity=np.array([0.0, 0.0]),
            verifier_approved=True, verifier_reason="Safe",
            risk_score=0.0, replanned=False, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=False,
            min_debris_distance=5.0, distance_to_target=10.0
        )
        self.logger.reset()
        self.assertEqual(len(self.logger.records), 0)

    def test_event_tracking_on_rejection(self):
        self.logger.log_step(
            step=1, position=np.array([4.5, 4.5]),
            velocity=np.array([0.0, 0.0]), proposed_action=5,
            predicted_position=np.array([5.5, 5.5]),
            predicted_velocity=np.array([1.0, 1.0]),
            verifier_approved=False, verifier_reason="Collision",
            risk_score=0.9, replanned=True, replanned_action=0,
            reward=-1.0, mission_status="ACTIVE",
            escape_mode=False, intervention=True,
            min_debris_distance=0.3, distance_to_target=6.0
        )
        self.assertEqual(
            self.logger.event_tracker.count_events(EventType.ACTION_REJECTED), 1
        )
        self.assertEqual(
            self.logger.event_tracker.count_events(EventType.COLLISION_AVOIDED), 1
        )


class TestMissionLogger(unittest.TestCase):
    """Test mission logging."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = MissionLogger(output_dir=self.temp_dir)

    def test_mission_lifecycle(self):
        self.logger.log_mission_start({
            "world_size": [10.0, 10.0],
            "start_position": [1.0, 1.0],
            "target_position": [9.0, 9.0]
        })
        self.logger.log_milestone(10, "Halfway point")
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={"test": 1}
        )
        self.assertEqual(len(self.logger.milestones), 3)

    def test_mission_start_milestone(self):
        self.logger.log_mission_start({
            "world_size": [10.0, 10.0],
            "start_position": [1.0, 1.0],
            "target_position": [9.0, 9.0]
        })
        self.assertEqual(len(self.logger.milestones), 1)
        self.assertEqual(self.logger.milestones[0]["milestone"], "Mission Started")

    def test_mission_end_sets_outcome(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={}
        )
        self.assertIsNotNone(self.logger.mission_outcome)
        self.assertTrue(self.logger.mission_outcome["success"])
        self.assertTrue(self.logger.mission_outcome["target_reached"])

    def test_mission_report(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={}
        )
        report = self.logger.generate_mission_report()
        self.assertIn("MISSION REPORT", report)
        self.assertIn("SUCCESS", report)

    def test_mission_report_failure(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=200, success=False, total_reward=-50.0,
            position=np.array([5.0, 5.0]),
            target_reached=False, stats={}
        )
        report = self.logger.generate_mission_report()
        self.assertIn("FAILURE", report)

    def test_set_phase(self):
        self.logger.set_phase("navigation")
        self.assertEqual(self.logger._phase, "navigation")

    def test_log_escape_event(self):
        self.logger.log_escape_event(10, "Rejection loop")
        self.assertEqual(len(self.logger.milestones), 1)
        self.assertIn("Escape Mode", self.logger.milestones[0]["milestone"])

    def test_save_mission_log(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={}
        )
        filepath = self.logger.save_mission_log("test_mission.json")
        self.assertTrue(os.path.exists(filepath))

    def test_save_mission_log_content(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={}
        )
        import json
        filepath = self.logger.save_mission_log("test_mission_data.json")
        with open(filepath, "r") as f:
            data = json.load(f)
        self.assertIn("milestones", data)
        self.assertIn("outcome", data)
        self.assertTrue(data["outcome"]["success"])

    def test_reset(self):
        self.logger.log_mission_start({})
        self.logger.log_mission_end(
            step=50, success=True, total_reward=100.0,
            position=np.array([9.0, 9.0]),
            target_reached=True, stats={}
        )
        self.logger.reset()
        self.assertEqual(len(self.logger.milestones), 0)
        self.assertIsNone(self.logger.mission_outcome)


if __name__ == "__main__":
    unittest.main()
