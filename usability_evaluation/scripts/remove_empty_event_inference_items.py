import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset_inference"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_DIR = ROOT / f"dataset_inference_backup_before_empty_event_filter_{STAMP}"
REPORT_PATH = ROOT / f"dataset_inference_empty_event_filter_report_{STAMP}.json"


def item_id(item: dict) -> str:
    return str(item.get("doc_id") or item.get("id") or item.get("doc_key") or "")


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    BACKUP_DIR.mkdir(parents=True, exist_ok=False)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(DATA_DIR),
        "backup_dir": str(BACKUP_DIR),
        "files": {},
    }

    for path in sorted(DATA_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        kept = [item for item in data if item.get("events")]
        removed = [item for item in data if not item.get("events")]

        shutil.copy2(path, BACKUP_DIR / path.name)

        if removed:
            path.write_text(
                json.dumps(kept, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        report["files"][path.name] = {
            "before": len(data),
            "after": len(kept),
            "removed": len(removed),
            "removed_ids": [item_id(item) for item in removed],
        }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
