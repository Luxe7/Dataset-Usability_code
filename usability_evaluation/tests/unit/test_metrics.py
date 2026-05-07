from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.core.models import DatasetSchema
from l4ee.match.runner import compute_doc_match


class MetricsTests(unittest.TestCase):
    def test_compute_doc_match_triplet(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        gold_doc = {
            "doc_id": "x",
            "text": "Alice attacked Bob.",
            "events": [
                {
                    "event_type": "Attack",
                    "arguments": [
                        {"role": "Attacker", "value": "Alice"},
                        {"role": "Target", "value": "Bob"},
                    ],
                }
            ],
        }
        pred_events = [
            {
                "event_type": "Attack",
                "arguments": [
                    {"role": "Attacker", "value": "Alice"},
                    {"role": "Target", "value": "Bob"},
                ],
            }
        ]
        match = compute_doc_match(gold_doc, pred_events, schema)
        self.assertEqual(match["eae_triplet_tp"], 2)
        self.assertEqual(match["eae_triplet_fp"], 0)
        self.assertEqual(match["eae_triplet_fn"], 0)

    def test_full_event_strict_requires_all_arguments_exact(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {
                        "roles": ["Attacker", "Target", "Time"],
                        "core_roles": ["Attacker", "Target"],
                    }
                },
            },
            "toy",
        )
        gold_doc = {
            "doc_id": "x",
            "text": "Alice attacked Bob yesterday.",
            "events": [
                {
                    "event_type": "Attack",
                    "arguments": [
                        {"role": "Attacker", "value": "Alice"},
                        {"role": "Target", "value": "Bob"},
                        {"role": "Time", "value": "yesterday"},
                    ],
                }
            ],
        }
        pred_events = [
            {
                "event_type": "Attack",
                "arguments": [
                    {"role": "Attacker", "value": "Alice"},
                    {"role": "Target", "value": "Bob"},
                ],
            }
        ]

        match = compute_doc_match(gold_doc, pred_events, schema)

        self.assertEqual(match["full_relaxed_tp"], 1)
        self.assertEqual(match["full_relaxed_fp"], 0)
        self.assertEqual(match["full_relaxed_fn"], 0)
        self.assertEqual(match["full_strict_tp"], 0)
        self.assertEqual(match["full_strict_fp"], 1)
        self.assertEqual(match["full_strict_fn"], 1)


if __name__ == "__main__":
    unittest.main()
