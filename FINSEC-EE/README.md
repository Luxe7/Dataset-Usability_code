# FINSEC-EE

FINSEC-EE is an English financial event extraction dataset. It contains
corporate financial disclosure and press-release style documents with annotated
event triggers and event arguments.

The public release package is centered on two files:

| File | Description |
| --- | --- |
| `FINSEC-EE.json` | Main dataset file. A JSON array of documents with full text, event mentions, trigger spans, and argument spans. |
| `FINSEC-EE_schema.json` | Event ontology. Defines the supported event types and their required and optional argument roles. |

## Dataset Statistics

| Metric | Value |
| --- | ---: |
| Documents | 3,077 |
| Documents with annotated events | 3,077 |
| Event mentions | 5,081 |
| Argument mentions | 21,609 |
| Event types | 10 |
| Unique ticker prefixes in `doc_id` | 435 |
| Accession years encoded in `doc_id` | 2015-2024 |
| Main file size | 23,487,326 bytes |

## Event Types

| Event type | Event mentions | Required roles | Optional roles |
| --- | ---: | --- | --- |
| `EarningsRelease` | 1,636 | `Company`, `Period` | `Revenue`, `EPS`, `Net Income` |
| `MAnnouncement` | 1,273 | `Acquirer`, `Target`, `Deal Value`, `Payment Type` | None |
| `MACompletion` | 765 | `Acquirer`, `Target`, `Close Date` | `Final Value` |
| `ExecutiveChange` | 428 | `Person`, `Role`, `Org`, `Effective Date` | `Predecessor` |
| `AssetImpairment` | 319 | `Company`, `Asset`, `Charge Amount`, `Period` | `Segment` |
| `DividendChange` | 260 | `Company`, `Change Type`, `Amount` | `Record Date`, `Pay Date` |
| `Restructuring` | 198 | `Company`, `Timeline` | `Cost`, `Location`, `Headcount` |
| `LegalSettlement` | 185 | `Amount` | `Plaintiff`, `Defendant`, `Regulator`, `Effective Date` |
| `MADeal` | 10 | `Acquirer` | `Target`, `Acquired Company`, `Acquired Asset`, `Target Securities`, `Seller`, `Transaction Value`, `Payment Method`, `Offer Price`, `Offer Type`, `Announcement Date`, `Closing Date`, `Transaction Type` |
| `CybersecurityIncident` | 7 | `Company`, `Incident Type`, `Impact` | `Discovery Date`, `Remediation` |

The authoritative role inventory is `FINSEC-EE_schema.json`. Use that file in
code instead of hard-coding the table above.

## Data Format

`FINSEC-EE.json` is a UTF-8 encoded JSON array. Each item has this structure:

```json
{
  "doc_id": "AAPL_0000320193-18-000142_ex991",
  "text": "Full document text...",
  "events": [
    {
      "event_type": "DividendChange",
      "trigger": {
        "text": "declared",
        "char_span": [1917, 1925]
      },
      "arguments": [
        {
          "role": "Company",
          "text": "Apple",
          "char_span": [1886, 1891]
        }
      ]
    }
  ]
}
```

Field meanings:

| Field | Meaning |
| --- | --- |
| `doc_id` | Document identifier. The prefix before the first underscore is the ticker-like company symbol. The middle component follows an SEC accession-style pattern. |
| `text` | Full document text used as the annotation surface. |
| `events` | List of annotated event mentions in the document. |
| `event_type` | Event label. Must appear in `FINSEC-EE_schema.json`. |
| `trigger.text` | Text span that evokes the event. |
| `trigger.char_span` | Character span for the trigger in `text`. |
| `arguments[].role` | Event argument role label. |
| `arguments[].text` | Argument text span. |
| `arguments[].char_span` | Character span for the argument in `text`. |

Character spans are zero-based and end-exclusive: `text[start:end]` equals the
annotated `text` value. In this release, all 26,690 trigger and argument spans
match their corresponding document text.

## Loading Example

```python
import json
from collections import Counter

with open("FINSEC-EE.json", "r", encoding="utf-8") as f:
    docs = json.load(f)

event_counts = Counter(
    event["event_type"]
    for doc in docs
    for event in doc["events"]
)

print(len(docs))
print(event_counts)

# Span check for the first trigger.
event = docs[0]["events"][0]
start, end = event["trigger"]["char_span"]
assert docs[0]["text"][start:end] == event["trigger"]["text"]
```

## Suggested Uses

FINSEC-EE can be used for:

- financial event detection and classification;
- event trigger extraction;
- event argument extraction;
- role labeling for financial event schemas;
- document-level information extraction from financial disclosures.

No train/dev/test split is included. If you publish results on this dataset,
report the exact split strategy, random seed, and preprocessing choices.

## Source And Limitations

The documents are corporate financial disclosure and press-release style texts,
identified by ticker-like prefixes and SEC accession-style document identifiers.
The dataset is intended for natural language processing research and model
development.

Do not treat the annotations or document text as investment, accounting, legal,
or compliance advice. Financial documents can contain forward-looking statements,
restatements, risk language, and issuer-specific terminology. Models trained on
this data should be evaluated before use in production or high-stakes settings.

## License

The dataset annotations, schema, curation, formatting, and packaging are released
under the Creative Commons Attribution 4.0 International license. See
`LICENSE`.

The source document text included in `FINSEC-EE.json` may remain subject to
rights, terms, or restrictions of the original publishers or filers. The license
does not grant rights that the dataset contributors do not own. Users are
responsible for checking whether their intended use of the source texts is
permitted.

## Citation

If you use FINSEC-EE in research, cite the dataset name, the release date or
version you used, and the URL or DOI of the release from which you obtained the
files.
