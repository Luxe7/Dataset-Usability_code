from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.core.config import load_experiment_config
from l4ee.pipeline import run_all


class RunAllIntegrationTests(unittest.TestCase):
    def test_run_all_on_toy_fixture(self) -> None:
        fixtures = ROOT / "tests" / "fixtures"
        temp_root = ROOT / "outputs" / "test_tmp_integration"
        if temp_root.exists():
            shutil.rmtree(temp_root, ignore_errors=True)
        try:
            (temp_root / "configs" / "datasets").mkdir(parents=True, exist_ok=True)
            (temp_root / "configs" / "experiments").mkdir(parents=True, exist_ok=True)

            dataset_config = {
                "dataset_name": "toy",
                "language": "en",
                "schema": {"source": "file", "path": str(fixtures / "toy_schema.json"), "format": "schema_json"},
                "gold": {"source": "file", "path": str(fixtures / "toy_gold.json"), "format": "gold_json"},
                "predictions": [
                    {
                        "path": str(fixtures / "toy_predictions.jsonl"),
                        "format": "jsonl_embedded",
                        "model": "toy-model",
                        "method": "toy-method",
                        "run_id": "run_1",
                    }
                ],
                "alias_rules": {
                    "number_normalization": True,
                    "whitespace_normalization": True,
                    "punctuation_normalization": True,
                    "casefold": False,
                },
            }
            experiment_config = {
                "experiment_name": "toy_experiment",
                "seed": 42,
                "inputs": {"output_dir": "outputs", "datasets_dir": "configs/datasets"},
                "datasets": ["toy"],
                "repair": {"enabled": True, "levels": [0, 1, 2, 3, 4], "dedup_similarity_threshold": 0.8},
                "matching": {"eae_mode": "triplet", "event_matcher": "greedy", "full_event_mode": ["strict", "relaxed"]},
                "slices": {"length_buckets": [32, 64], "density_buckets": [1, 2], "tail_split": [0.2, 0.6, 1.0]},
                "stability": {"enabled": True, "analysis_level": 0, "bootstrap_samples": 10},
                "report": {"export_tex": True, "export_fig_csv": True, "export_error_cases": True, "error_cases_top_n": 5},
                "runtime": {"severe_fp_event_threshold": 1},
            }

            dataset_path = temp_root / "configs" / "datasets" / "toy.yaml"
            experiment_path = temp_root / "configs" / "experiments" / "toy.yaml"
            dataset_path.write_text(json.dumps(dataset_config, ensure_ascii=False, indent=2), encoding="utf-8")
            experiment_path.write_text(json.dumps(experiment_config, ensure_ascii=False, indent=2), encoding="utf-8")

            config = load_experiment_config(experiment_path)
            run_all(config)

            report_dir = temp_root / "outputs" / "toy_experiment" / "reports"
            self.assertTrue((report_dir / "main_results.csv").exists())
            self.assertTrue((report_dir / "structure_repair_table.csv").exists())
            self.assertTrue((report_dir / "taxonomy_table.csv").exists())
            self.assertTrue((report_dir / "issue_table.csv").exists())
            self.assertTrue((report_dir / "appendix_cases.md").exists())
            main_results = (report_dir / "main_results.csv").read_text(encoding="utf-8")
            self.assertIn("engineering_usability_score_mean", main_results)
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
