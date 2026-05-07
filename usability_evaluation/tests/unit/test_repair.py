from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.core.models import DatasetSchema
from l4ee.repair.runner import apply_repair_pipeline, repair_json


class RepairTests(unittest.TestCase):
    def test_repair_json_prefix(self) -> None:
        parsed, trace = repair_json('Result: {"id":"x","events":[]}')
        self.assertIsNotNone(parsed)
        self.assertTrue(any(item["action"] == "strip_non_json_prefix_suffix" for item in trace))

    def test_apply_repair_pipeline_level_2(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        row = {
            "doc_id": "x",
            "dataset": "toy",
            "model": "m",
            "method": "zero",
            "run_id": "run_1",
            "raw_output": 'Result: {"id":"x","events":{"event_type":"Attack","arguments":{"role":"Target","text":"Bob"}}}',
            "validated_output": None,
            "parse_ok": False,
            "schema_ok": False,
        }
        repaired = apply_repair_pipeline(row, schema, 2, 0.8)
        self.assertEqual(repaired["repair_level"], 2)
        self.assertIsInstance(repaired["repaired_output"]["events"], list)
        self.assertTrue(any(action == "strip_non_json_prefix_suffix" for action in repaired["repair_action_types"]))
        self.assertTrue(any(action == "wrap_single_event_object" for action in repaired["repair_action_types"]))
        self.assertTrue(any(action == "wrap_single_argument_object" for action in repaired["repair_action_types"]))

    def test_level_4_does_not_cleanup_without_matching_error_codes(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        row = {
            "doc_id": "x",
            "dataset": "toy",
            "model": "m",
            "method": "zero",
            "run_id": "run_1",
            "raw_output": '{"id":"x","events":[{"event_type":"Attack","arguments":[{"role":"Attacker","text":"Alice"},{"role":"Target","text":"Bob"}]}]}',
            "validated_output": None,
            "parse_ok": True,
            "schema_ok": True,
            "text": "Alice attacked Bob.",
        }
        repaired = apply_repair_pipeline(row, schema, 4, 0.8)
        self.assertEqual(repaired["repair_actions_count"], 0)
        self.assertEqual(repaired["num_events_removed"], 0)
        self.assertEqual(repaired["num_args_removed"], 0)

    def test_level_4_cleanup_is_triggered_by_duplicate_self_issue(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        raw_output = (
            '{"id":"x","events":['
            '{"event_type":"Attack","arguments":[{"role":"Attacker","text":"Alice"},{"role":"Target","text":"Bob"}]},'
            '{"event_type":"Attack","arguments":[{"role":"Attacker","text":"Alice"},{"role":"Target","text":"Bob"}]}'
            ']}'
        )
        row = {
            "doc_id": "x",
            "dataset": "toy",
            "model": "m",
            "method": "zero",
            "run_id": "run_1",
            "raw_output": raw_output,
            "validated_output": None,
            "parse_ok": True,
            "schema_ok": True,
            "text": "Alice attacked Bob.",
        }
        repaired = apply_repair_pipeline(row, schema, 4, 0.8)
        self.assertIn("remove_duplicate_event", repaired["repair_action_types"])
        self.assertEqual(repaired["duplicate_event_count"], 1)
        self.assertEqual(len(repaired["repaired_output"]["events"]), 1)

    def test_level_4_cleanup_prunes_schema_invalid_predictions(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]},
                    "Transport": {"roles": ["Vehicle"], "core_roles": ["Vehicle"]},
                },
            },
            "toy",
        )
        raw_output = (
            '{"id":"x","events":['
            '{"event_type":"Unknown","arguments":[{"role":"Attacker","text":"Alice"}]},'
            '{"event_type":"Attack","arguments":['
            '{"role":"Attacker","text":"Alice"},'
            '{"role":"Vehicle","text":"car"},'
            '{"role":"","text":"nobody"},'
            '{"role":"Target","text":""}'
            ']}'
            ']}'
        )
        row = {
            "doc_id": "x",
            "dataset": "toy",
            "model": "m",
            "method": "zero",
            "run_id": "run_1",
            "raw_output": raw_output,
            "validated_output": None,
            "parse_ok": True,
            "schema_ok": False,
            "text": "Alice attacked Bob.",
        }

        repaired = apply_repair_pipeline(row, schema, 4, 0.8)

        self.assertIn("remove_invalid_event_type", repaired["repair_action_types"])
        self.assertIn("remove_out_of_schema_argument", repaired["repair_action_types"])
        self.assertIn("remove_empty_argument", repaired["repair_action_types"])
        self.assertEqual(repaired["num_events_removed"], 1)
        self.assertEqual(repaired["num_args_removed"], 3)
        events = repaired["repaired_output"]["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "Attack")
        self.assertEqual(len(events[0]["arguments"]), 1)
        self.assertEqual(events[0]["arguments"][0]["role"], "Attacker")
        self.assertEqual(events[0]["arguments"][0]["value"], "Alice")


if __name__ == "__main__":
    unittest.main()
