# FinNews-EE

FinNews-EE is a Chinese financial news event extraction dataset. It contains document-level news text, event annotations, argument annotations, and a schema describing event types and argument roles.

This repository is intended to provide the dataset and schema used by the accompanying evaluation pipeline. It does not include model outputs or evaluation results.

## Repository Structure

```text
data/
  FinNews-EE.json
schemas/
  FinNews-EE_schema.json
README.md
```

## Dataset Statistics

| Item | Count |
| --- | ---: |
| Documents | 4,492 |
| Event mentions | 7,434 |
| Argument mentions | 27,583 |
| Event types | 32 |

## Files

### `data/FinNews-EE.json`

The dataset is stored as a JSON list. Each item has the following structure:

```json
{
  "doc_id": "01018",
  "text": "...",
  "events": [
    {
      "event_type": "基金设立与出资",
      "trigger": {
        "text": "成立",
        "char_span": [362, 364]
      },
      "arguments": [
        {
          "role": "基金名称",
          "text": "天津家寓股权投资基金",
          "char_span": [350, 360]
        }
      ]
    }
  ]
}
```

Field meanings:

- `doc_id`: document identifier.
- `text`: original Chinese financial news text.
- `events`: annotated event mentions in the document.
- `event_type`: event type label.
- `trigger.text`: trigger string.
- `trigger.char_span`: character span of the trigger in `text`, using half-open offsets `[start, end)`.
- `arguments`: annotated arguments for the event.
- `arguments[].role`: argument role label.
- `arguments[].text`: argument string.
- `arguments[].char_span`: character span of the argument in `text`, using half-open offsets `[start, end)`.

### `schemas/FinNews-EE_schema.json`

The schema defines the event inventory and role inventory. Each event type contains:

- `description`: optional event description.
- `roles`: all valid roles for the event type.
- `core_roles`: core roles used for stricter event-structure evaluation.

## Event Types

The dataset contains 32 event types:

| Event Type | Count |
| --- | ---: |
| 并购重组 | 291 |
| 产品发布与量产进展 | 312 |
| 产品与药品注册获批 | 40 |
| 风险警示 | 57 |
| 高管任免与人事变动 | 134 |
| 公募基金发行募集 | 20 |
| 公司上市 | 968 |
| 股东增减持 | 651 |
| 股份回购 | 381 |
| 股票涨停 | 5 |
| 股权融资 | 148 |
| 规则出台 | 850 |
| 合同签订与项目中标 | 143 |
| 机构调研 | 528 |
| 机构设立与揭牌 | 293 |
| 基金设立与出资 | 183 |
| 基金投资 | 5 |
| 监管调查与处罚 | 430 |
| 监管与行业评价结果发布 | 48 |
| 控制权变更 | 36 |
| 破产重整 | 36 |
| 融资净买入 | 5 |
| 诉讼仲裁与投资者索赔 | 40 |
| 退市 | 107 |
| 现金分红与利润分配 | 235 |
| 限售股解禁与股份上市流通 | 27 |
| 信用评级调整 | 62 |
| 业绩披露 | 303 |
| 业绩预告 | 293 |
| 业务资格与牌照取得 | 75 |
| 债券融资 | 113 |
| 政策发布 | 615 |

## Offset Policy

All spans are character offsets over the exact `text` field. Text content is preserved as-is so that trigger and argument offsets remain valid.

Some documents may contain public URLs or contact email addresses that appeared in the original financial news text. These strings are retained as source text because masking them would invalidate the span annotations.

## Loading Example

```python
import json
from pathlib import Path

docs = json.loads(Path("data/FinNews-EE.json").read_text(encoding="utf-8"))
schema = json.loads(Path("schemas/FinNews-EE_schema.json").read_text(encoding="utf-8"))

print(len(docs))
print(len(schema["event_types"]))
```

## Use With the Evaluation Pipeline

In the evaluation pipeline, a dataset config can point to this repository as follows:

```json
{
  "dataset_name": "FinNews-EE",
  "language": "zh",
  "schema": {
    "source": "file",
    "path": "schemas/FinNews-EE_schema.json",
    "format": "schema_json"
  },
  "gold": {
    "source": "file",
    "path": "data/FinNews-EE.json",
    "format": "gold_json"
  }
}
```

Prediction files are not included in this repository. They should be generated separately and referenced by the evaluation config.

## Notes

- The repository contains gold annotations and schema only.
- It does not contain model predictions, evaluation outputs, caches, or compressed backups.
- The dataset is intended for academic evaluation of event extraction systems.
