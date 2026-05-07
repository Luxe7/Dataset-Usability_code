"""Event and argument matching helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any

from l4ee.core.models import DatasetSchema
from l4ee.semantics.rules import normalize_text


JsonDict = dict[str, Any]


def argument_counter(event: JsonDict, schema: DatasetSchema) -> Counter[tuple[str, str]]:
    """Build a normalized multiset of argument role-value pairs."""

    counter: Counter[tuple[str, str]] = Counter()
    for argument in event.get("arguments", []) or []:
        if not isinstance(argument, dict):
            continue
        role = str(argument.get("role", "")).strip()
        value = str(argument.get("value", argument.get("text", ""))).strip()
        if not role or not value:
            continue
        counter[(role, normalize_text(value, schema))] += 1
    return counter


def build_triplets(events: list[JsonDict], schema: DatasetSchema) -> Counter[tuple[str, str, str]]:
    """Build normalized EAE triplets from events."""

    triplets: Counter[tuple[str, str, str]] = Counter()
    for event in events:
        event_type = str(event.get("event_type", "")).strip()
        for role, value in argument_counter(event, schema).elements():
            triplets[(event_type, role, value)] += 1
    return triplets


def score_event_similarity(gold_event: JsonDict, pred_event: JsonDict, schema: DatasetSchema) -> float:
    """Score two events for event-level matching."""

    if gold_event.get("event_type") != pred_event.get("event_type"):
        return 0.0
    gold_args = argument_counter(gold_event, schema)
    pred_args = argument_counter(pred_event, schema)
    if not gold_args and not pred_args:
        return 1.0
    overlap = sum((gold_args & pred_args).values())
    total = sum(gold_args.values()) + sum(pred_args.values())
    return (2 * overlap / total) if total else 0.0


def match_events_greedy(gold_events: list[JsonDict], pred_events: list[JsonDict], schema: DatasetSchema) -> JsonDict:
    """Greedy event matcher used when Hungarian dependencies are unavailable."""

    candidates: list[tuple[float, int, int]] = []
    for gold_index, gold_event in enumerate(gold_events):
        for pred_index, pred_event in enumerate(pred_events):
            score = score_event_similarity(gold_event, pred_event, schema)
            if score > 0:
                candidates.append((score, gold_index, pred_index))
    candidates.sort(reverse=True)

    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    pairs: list[JsonDict] = []
    for score, gold_index, pred_index in candidates:
        if gold_index in matched_gold or pred_index in matched_pred:
            continue
        matched_gold.add(gold_index)
        matched_pred.add(pred_index)
        pairs.append(
            {
                "gold_index": gold_index,
                "pred_index": pred_index,
                "score": score,
                "gold_event_type": gold_events[gold_index].get("event_type", ""),
                "pred_event_type": pred_events[pred_index].get("event_type", ""),
            }
        )

    return {
        "pairs": pairs,
        "unmatched_gold_indices": [index for index in range(len(gold_events)) if index not in matched_gold],
        "unmatched_pred_indices": [index for index in range(len(pred_events)) if index not in matched_pred],
    }


def _role_to_values(event: JsonDict, schema: DatasetSchema) -> dict[str, Counter[str]]:
    mapping: dict[str, Counter[str]] = {}
    for role, value in argument_counter(event, schema).elements():
        mapping.setdefault(role, Counter())[value] += 1
    return mapping


def _full_event_ok(gold_event: JsonDict, pred_event: JsonDict, schema: DatasetSchema, mode: str) -> bool:
    if gold_event.get("event_type") != pred_event.get("event_type"):
        return False

    event_type = str(gold_event.get("event_type", ""))
    gold_map = _role_to_values(gold_event, schema)
    pred_map = _role_to_values(pred_event, schema)

    if mode == "strict":
        return gold_map == pred_map

    core_roles = schema.core_roles(event_type) or schema.required_roles(event_type)
    for role in core_roles:
        if gold_map.get(role, Counter()) != pred_map.get(role, Counter()):
            return False
    return True


def collect_arg_matches(
    gold_events: list[JsonDict],
    pred_events: list[JsonDict],
    pairs: list[JsonDict],
    unmatched_gold_indices: list[int],
    unmatched_pred_indices: list[int],
    schema: DatasetSchema,
) -> JsonDict:
    """Collect argument-level counts and mismatch breakdown from matched events."""

    tp = 0
    fp = 0
    fn = 0
    role_confusions: list[JsonDict] = []
    value_mismatches: list[JsonDict] = []
    missing_args: list[JsonDict] = []
    spurious_args: list[JsonDict] = []
    full_strict_tp = 0
    full_strict_fp = 0
    full_strict_fn = 0
    full_relaxed_tp = 0
    full_relaxed_fp = 0
    full_relaxed_fn = 0

    for pair in pairs:
        gold_event = gold_events[pair["gold_index"]]
        pred_event = pred_events[pair["pred_index"]]
        gold_counter = argument_counter(gold_event, schema)
        pred_counter = argument_counter(pred_event, schema)
        tp += sum((gold_counter & pred_counter).values())
        fp += sum((pred_counter - gold_counter).values())
        fn += sum((gold_counter - pred_counter).values())

        gold_values_by_role = _role_to_values(gold_event, schema)
        pred_values_by_role = _role_to_values(pred_event, schema)
        all_roles = set(gold_values_by_role) | set(pred_values_by_role)
        for role in all_roles:
            gold_values = gold_values_by_role.get(role, Counter())
            pred_values = pred_values_by_role.get(role, Counter())
            for value in (gold_values - pred_values).elements():
                if any(value in counter for other_role, counter in pred_values_by_role.items() if other_role != role):
                    target_role = next(other_role for other_role, counter in pred_values_by_role.items() if other_role != role and value in counter)
                    role_confusions.append(
                        {
                            "event_type": gold_event.get("event_type", ""),
                            "gold_role": role,
                            "pred_role": target_role,
                            "value": value,
                        }
                    )
                elif pred_values:
                    value_mismatches.append(
                        {
                            "event_type": gold_event.get("event_type", ""),
                            "role": role,
                            "gold_value": value,
                            "pred_values": sorted(pred_values.elements()),
                        }
                    )
                else:
                    missing_args.append({"event_type": gold_event.get("event_type", ""), "role": role, "value": value})
            for value in (pred_values - gold_values).elements():
                if any(value in counter for other_role, counter in gold_values_by_role.items() if other_role != role):
                    continue
                if not gold_values:
                    spurious_args.append({"event_type": pred_event.get("event_type", ""), "role": role, "value": value})

        if _full_event_ok(gold_event, pred_event, schema, "strict"):
            full_strict_tp += 1
        else:
            full_strict_fp += 1
            full_strict_fn += 1

        if _full_event_ok(gold_event, pred_event, schema, "relaxed"):
            full_relaxed_tp += 1
        else:
            full_relaxed_fp += 1
            full_relaxed_fn += 1

    for index in unmatched_gold_indices:
        fn += sum(argument_counter(gold_events[index], schema).values())
        full_strict_fn += 1
        full_relaxed_fn += 1
    for index in unmatched_pred_indices:
        fp += sum(argument_counter(pred_events[index], schema).values())
        full_strict_fp += 1
        full_relaxed_fp += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "role_confusions": role_confusions,
        "value_mismatches": value_mismatches,
        "missing_args": missing_args,
        "spurious_args": spurious_args,
        "full_strict_tp": full_strict_tp,
        "full_strict_fp": full_strict_fp,
        "full_strict_fn": full_strict_fn,
        "full_relaxed_tp": full_relaxed_tp,
        "full_relaxed_fp": full_relaxed_fp,
        "full_relaxed_fn": full_relaxed_fn,
    }


def compute_doc_match(gold_doc: JsonDict, pred_events: list[JsonDict], schema: DatasetSchema) -> JsonDict:
    """Compute all document-level matching artifacts."""

    gold_events = [event for event in list(gold_doc.get("events", []) or []) if isinstance(event, dict)]
    pred_events = [event for event in list(pred_events or []) if isinstance(event, dict)]

    gold_types_counter = Counter(str(event.get("event_type", "")) for event in gold_events)
    pred_types_counter = Counter(str(event.get("event_type", "")) for event in pred_events)
    gold_types_set = set(gold_types_counter)
    pred_types_set = set(pred_types_counter)

    ed_set_tp = len(gold_types_set & pred_types_set)
    ed_set_fp = len(pred_types_set - gold_types_set)
    ed_set_fn = len(gold_types_set - pred_types_set)

    ed_multiset_tp = sum((gold_types_counter & pred_types_counter).values())
    ed_multiset_fp = sum((pred_types_counter - gold_types_counter).values())
    ed_multiset_fn = sum((gold_types_counter - pred_types_counter).values())

    gold_triplets = build_triplets(gold_events, schema)
    pred_triplets = build_triplets(pred_events, schema)
    eae_triplet_tp = sum((gold_triplets & pred_triplets).values())
    eae_triplet_fp = sum((pred_triplets - gold_triplets).values())
    eae_triplet_fn = sum((gold_triplets - pred_triplets).values())

    matching = match_events_greedy(gold_events, pred_events, schema)
    arg_match = collect_arg_matches(
        gold_events,
        pred_events,
        matching["pairs"],
        matching["unmatched_gold_indices"],
        matching["unmatched_pred_indices"],
        schema,
    )

    return {
        "doc_id": gold_doc["doc_id"],
        "text": gold_doc.get("text", ""),
        "gold_event_count": len(gold_events),
        "pred_event_count": len(pred_events),
        "gold_arg_count": sum(sum(argument_counter(event, schema).values()) for event in gold_events),
        "pred_arg_count": sum(sum(argument_counter(event, schema).values()) for event in pred_events),
        "ed_set_tp": ed_set_tp,
        "ed_set_fp": ed_set_fp,
        "ed_set_fn": ed_set_fn,
        "ed_multiset_tp": ed_multiset_tp,
        "ed_multiset_fp": ed_multiset_fp,
        "ed_multiset_fn": ed_multiset_fn,
        "eae_triplet_tp": eae_triplet_tp,
        "eae_triplet_fp": eae_triplet_fp,
        "eae_triplet_fn": eae_triplet_fn,
        "eae_eventmatched_tp": arg_match["tp"],
        "eae_eventmatched_fp": arg_match["fp"],
        "eae_eventmatched_fn": arg_match["fn"],
        "full_strict_tp": arg_match["full_strict_tp"],
        "full_strict_fp": arg_match["full_strict_fp"],
        "full_strict_fn": arg_match["full_strict_fn"],
        "full_relaxed_tp": arg_match["full_relaxed_tp"],
        "full_relaxed_fp": arg_match["full_relaxed_fp"],
        "full_relaxed_fn": arg_match["full_relaxed_fn"],
        "event_pairs": matching["pairs"],
        "unmatched_gold_indices": matching["unmatched_gold_indices"],
        "unmatched_pred_indices": matching["unmatched_pred_indices"],
        "role_confusions": arg_match["role_confusions"],
        "value_mismatches": arg_match["value_mismatches"],
        "missing_args": arg_match["missing_args"],
        "spurious_args": arg_match["spurious_args"],
        "gold_events": gold_events,
        "pred_events": pred_events,
    }
