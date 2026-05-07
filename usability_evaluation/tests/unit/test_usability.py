from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.usability.scoring import ErrorDrivenUsabilityScorer


class UsabilityScoringTests(unittest.TestCase):
    def test_no_errors_gives_full_score(self) -> None:
        scorer = ErrorDrivenUsabilityScorer.from_config({"enabled": True, "score_scale": 100.0, "unusable_threshold": 60.0})
        result = scorer.score_issue_counts({})
        self.assertEqual(result["engineering_usability_score"], 100.0)
        self.assertFalse(result["engineering_usability_unusable"])

    def test_higher_severity_error_gets_lower_score(self) -> None:
        scorer = ErrorDrivenUsabilityScorer.from_config({"enabled": True, "score_scale": 100.0, "unusable_threshold": 60.0})
        minor = scorer.score_issue_counts({"VALUE_ERROR": 1})
        severe = scorer.score_issue_counts({"JSON_PARSE_ERROR": 1})
        self.assertGreater(minor["engineering_usability_score"], severe["engineering_usability_score"])
        self.assertTrue(severe["engineering_usability_unusable"])

    def test_multiple_errors_compound_penalty(self) -> None:
        scorer = ErrorDrivenUsabilityScorer.from_config({"enabled": True, "score_scale": 100.0, "unusable_threshold": 60.0})
        single = scorer.score_issue_counts({"ROLE_ERROR": 1})
        multiple = scorer.score_issue_counts({"ROLE_ERROR": 1, "EVENT_TYPE_ERROR": 1})
        self.assertGreater(single["engineering_usability_score"], multiple["engineering_usability_score"])

    def test_repeated_issue_count_lowers_score(self) -> None:
        scorer = ErrorDrivenUsabilityScorer.from_config({"enabled": True, "score_scale": 100.0, "unusable_threshold": 60.0})
        single = scorer.score_issue_counts({"DUPLICATE_ARGUMENT": 1})
        repeated = scorer.score_issue_counts({"DUPLICATE_ARGUMENT": 3})
        self.assertGreater(single["engineering_usability_score"], repeated["engineering_usability_score"])


if __name__ == "__main__":
    unittest.main()
