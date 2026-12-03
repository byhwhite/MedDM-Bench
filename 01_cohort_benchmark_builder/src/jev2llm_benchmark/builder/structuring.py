"""Normalize candidates, validate model proposals, and write accepted/review streams."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Mapping, Protocol

from .. import _json_compat as orjson
from pydantic import ValidationError

from ..io import AppendOnlyJsonlWriter, iter_jsonl
from ..providers.http import ProviderError
from ..schemas import (
    BenchmarkItem,
    ChoiceCriteria,
    ChoiceGold,
    EvidenceSpan,
    GoldGrade,
    GoldRecord,
    ItemMetadata,
    NoulGold,
    PrivateProvenanceRecord,
    ProviderNormalizationAudit,
    ScoreCriteria,
    ScoreGold,
    SourceFamily,
)
from ..validation import validate_gold_pair, validate_item
from .normalization import NormalizationAudit
from .schemas import ExistingItemReview, StructureProposal, StructuringReviewRecord


class StructuringProvider(Protocol):
    model: str

    def structure(self, candidate_input: dict[str, Any], *, source_family: str, review_only: bool = False) -> StructureProposal | ExistingItemReview: ...


@dataclass(frozen=True, slots=True)
class CandidateEnvelope:
    candidate_id: str
    source_family: SourceFamily
    content_sha256: str
    cluster_sha256: str
    source_ref_hash: str
    source_year: int | None
    model_input: dict[str, Any]
    field_values: dict[str, Any]
    original_item: BenchmarkItem | None = None
    target_organ: str | None = None
    target_task_type: str | None = None
    passage_mappings: tuple[dict[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class StructuringStats:
    inspected: int
    accepted: int
    review: int
    rejected: int
    review_only: int
    provider_errors: int
    normalized: int


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(orjson.dumps(value, option=orjson.OPT_SORT_KEYS)).hexdigest()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _as_source_family(value: str) -> SourceFamily:
    if value == SourceFamily.PMC.value:
        return SourceFamily.PMC
    if value == SourceFamily.MIMIC.value:
        return SourceFamily.MIMIC
    raise ValueError("source-family must be mimic or pmc_patients")


def _flatten_strings(value: Any, *, path: str, output: dict[str, str]) -> None:
    if isinstance(value, str):
        output[path] = value
    elif isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            _flatten_strings(child, path=child_path, output=output)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_strings(child, path=f"{path}[{index}]", output=output)


def _get_path(value: Any, path: str) -> Any:
    current = value
    index = 0
    token = ""
    while index < len(path):
        character = path[index]
        if character == ".":
            if token:
                if not isinstance(current, dict) or token not in current:
                    raise KeyError(path)
                current = current[token]
                token = ""
            index += 1
            continue
        if character == "[":
            if token:
                if not isinstance(current, dict) or token not in current:
                    raise KeyError(path)
                current = current[token]
                token = ""
            close = path.find("]", index)
            if close < 0 or not isinstance(current, list):
                raise KeyError(path)
            current = current[int(path[index + 1 : close])]
            index = close + 1
            continue
        token += character
        index += 1
    if token:
        if not isinstance(current, dict) or token not in current:
            raise KeyError(path)
        current = current[token]
    return current


def normalize_candidate(raw: Mapping[str, Any], *, source_family: str) -> CandidateEnvelope:
    """Accept PMC staging records, minimal MIMIC candidates, or formal MIMIC items."""

    family = _as_source_family(source_family)
    original_item: BenchmarkItem | None = None
    target_organ: str | None = None
    target_task_type: str | None = None
    passage_mappings: tuple[dict[str, int], ...] = ()
    if family == SourceFamily.PMC:
        text = raw.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("PMC candidate requires non-empty text")
        claimed_hash = raw.get("content_sha256")
        content_hash = _hash_text(text)
        if claimed_hash is not None and claimed_hash != content_hash:
            raise ValueError("PMC content_sha256 does not match cleaned text")
        target_organ = raw.get("target_organ")
        target_task_type = raw.get("target_task_type")
        if target_organ is not None or target_task_type is not None:
            raise NotImplementedError(
                "PMC-Patients source is excluded from the public MIMIC-only MedDM-Bench release."
            )
        model_input = {
            "text": text,
                "source_year": raw.get("source_year"),
                "paragraphs": raw.get("paragraphs", []),
                "prefilter_organs": raw.get("organs", []),
                "prefilter_secondary_categories": raw.get("secondary_categories", []),
            }
        source_ref = str(raw.get("source_id") or raw.get("source_index") or content_hash)
        title_hash = raw.get("article_title_sha256")
        cluster_source = str(title_hash) if isinstance(title_hash, str) and len(title_hash) == 64 else source_ref
        source_year = raw.get("source_year") if isinstance(raw.get("source_year"), int) else None
        candidate_id = (
            _hash_text(f"{content_hash}\0{target_organ}\0{target_task_type}")
            if target_organ is not None and target_task_type is not None
            else content_hash
        )
    else:
        candidate_id = ""
        try:
            original_item = BenchmarkItem.model_validate(raw)
        except ValidationError:
            original_item = None
        if original_item is not None:
            model_input = {
                "item_id": original_item.item_id,
                "primitive": original_item.primitive.value,
                "organ": original_item.organ.value,
                "task_type": original_item.task_type.value,
                "question": original_item.question,
                "state": original_item.state,
                "criteria": original_item.criteria.model_dump(mode="json"),
                "metadata": {
                    "difficulty": original_item.metadata.difficulty.value,
                    "gold_grade": original_item.metadata.gold_grade.value,
                    "secondary_categories": [value.value for value in original_item.metadata.secondary_categories],
                    "scenarios": [value.value for value in original_item.metadata.scenarios],
                },
            }
            content_hash = _canonical_hash(model_input)
            source_ref = original_item.metadata.provenance_ref
            cluster_source = original_item.metadata.cluster_id
            source_year = original_item.metadata.source_year
        else:
            state = raw.get("state")
            if not isinstance(state, dict) or not state:
                raise ValueError("MIMIC candidate requires a non-empty state object or a formal BenchmarkItem")
            allowed = {
                "scenario", "organ", "task_type", "state", "target", "quality_score", "tags",
                "secondary_categories", "scenarios", "certainty_source", "source_year",
            }
            model_input = {key: raw[key] for key in allowed if key in raw}
            content_hash = _canonical_hash(model_input)
            source_ref = str(raw.get("admission_key") or raw.get("source_ref") or content_hash)
            cluster_source = str(raw.get("subject_key") or raw.get("cluster_ref") or source_ref)
            source_year = raw.get("source_year") if isinstance(raw.get("source_year"), int) else None
        candidate_id = content_hash
    strings: dict[str, str] = {}
    _flatten_strings(model_input, path="", output=strings)
    source_ref_hash = _hash_text(f"{family.value}:record:{source_ref}")
    cluster_hash = _hash_text(f"{family.value}:cluster:{cluster_source}")
    return CandidateEnvelope(
        candidate_id=candidate_id,
        source_family=family,
        content_sha256=content_hash,
        cluster_sha256=cluster_hash,
        source_ref_hash=source_ref_hash,
        source_year=source_year,
        model_input=model_input,
        field_values={**model_input, **strings},
        original_item=original_item,
        target_organ=target_organ,
        target_task_type=target_task_type,
        passage_mappings=passage_mappings,
    )


def _local_reasons(candidate: CandidateEnvelope, proposal: StructureProposal) -> list[str]:
    reasons: list[str] = []
    if candidate.target_organ is not None and proposal.primary_organ.value != candidate.target_organ:
        reasons.append("target.primary_organ_mismatch")
    if candidate.target_task_type is not None and proposal.task_type.value != candidate.target_task_type:
        reasons.append("target.task_type_mismatch")
    for span in proposal.evidence:
        value = candidate.field_values.get(span.field)
        if not isinstance(value, str):
            reasons.append("evidence.field_missing")
            continue
        if span.end > len(value) or value[span.start:span.end] != span.quote:
            reasons.append("evidence.exact_match")
    for field in proposal.state_fields:
        try:
            _get_path(candidate.model_input, field)
        except (KeyError, IndexError, ValueError):
            reasons.append("state.field_missing")
    for segment in proposal.event_structure:
        for field in segment.source_fields:
            try:
                _get_path(candidate.model_input, field)
            except (KeyError, IndexError, ValueError):
                reasons.append("event.field_missing")
    try:
        certainty_value = _get_path(candidate.model_input, proposal.certainty_source.field)
        if certainty_value != proposal.certainty_source.value:
            reasons.append("certainty.value_mismatch")
    except (KeyError, IndexError, ValueError):
        reasons.append("certainty.field_missing")
    if proposal.leakage_flags.any_flagged():
        reasons.append("model.leakage_flag")
    if proposal.gold_grade_suggestion in {GoldGrade.G1, GoldGrade.G2}:
        reasons.append("grade.model_proposal_not_auto")
    if proposal.certainty_source.kind == "llm_semantic_judgment":
        reasons.append("grade.complex_semantics_requires_g3_review")
    if proposal.gold_grade_suggestion == GoldGrade.G3 or proposal.requires_review:
        reasons.append("model.requires_review")
    return sorted(set(reasons))


def _opaque(prefix: str, digest: str, length: int) -> str:
    return f"{prefix}-{digest[:length]}"


def _build_records(
    candidate: CandidateEnvelope,
    proposal: StructureProposal,
    *,
    provider_model: str,
    normalization_audit: NormalizationAudit | None = None,
) -> tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]:
    item_id = _opaque(candidate.source_family.value.replace("_patients", ""), candidate.candidate_id, 24)
    provenance_ref = _opaque("prov", _hash_text("provenance:" + candidate.source_ref_hash), 40)
    cluster_id = _opaque("cluster", candidate.cluster_sha256, 40)
    state = {field: _get_path(candidate.model_input, field) for field in proposal.state_fields}
    evidence = [
        EvidenceSpan(field=span.field, start=span.start, end=span.end, quote_sha256=_hash_text(span.quote))
        for span in proposal.evidence
    ]
    item = BenchmarkItem(
        item_id=item_id,
        primitive=proposal.primitive,
        organ=proposal.primary_organ,
        task_type=proposal.task_type,
        question=proposal.question,
        state=state,
        criteria=proposal.criteria,
        metadata=ItemMetadata(
            source_family=candidate.source_family,
            source_year=candidate.source_year,
            difficulty=proposal.difficulty,
            gold_grade=proposal.gold_grade_suggestion,
            provenance_ref=provenance_ref,
            cluster_id=cluster_id,
            tags=["model_structured"],
            secondary_categories=proposal.secondary_categories,
            scenarios=proposal.scenarios,
            generation_method=f"openai_compat_structuring:{provider_model}",
            reviewed=False,
            quality_score=0.8 if proposal.gold_grade_suggestion == GoldGrade.G1 else 0.7,
        ),
    )
    gold = GoldRecord(
        item_id=item_id,
        answer=proposal.gold_candidate,
        grade=proposal.gold_grade_suggestion,
        evidence=evidence,
    )
    provenance = PrivateProvenanceRecord(
        provenance_ref=provenance_ref,
        item_id=item_id,
        source_family=candidate.source_family,
        source_record_id=f"sha256:{candidate.source_ref_hash}",
        source_cluster_id=f"sha256:{candidate.cluster_sha256}",
        source_path=None,
        locator={
            "candidate_sha256": candidate.candidate_id,
            **({"selected_passage_mappings": list(candidate.passage_mappings)} if candidate.passage_mappings else {}),
        },
        normalization_audit=(
            ProviderNormalizationAudit.model_validate(normalization_audit.model_dump(mode="json"))
            if normalization_audit is not None and normalization_audit.normalized
            else None
        ),
        content_sha256=candidate.content_sha256,
    )
    return item, gold, provenance


def _review_existing(candidate: CandidateEnvelope, proposal: ExistingItemReview) -> StructuringReviewRecord:
    assert candidate.original_item is not None
    reasons: list[str] = []
    for span in proposal.evidence:
        value = candidate.field_values.get(span.field)
        if not isinstance(value, str) or span.end > len(value) or value[span.start:span.end] != span.quote:
            reasons.append("evidence.exact_match")
    for field in proposal.state_fields:
        try:
            _get_path(candidate.model_input, field)
        except (KeyError, IndexError, ValueError):
            reasons.append("state.field_missing")
    for segment in proposal.event_structure:
        for field in segment.source_fields:
            try:
                _get_path(candidate.model_input, field)
            except (KeyError, IndexError, ValueError):
                reasons.append("event.field_missing")
    if proposal.leakage_flags.any_flagged():
        reasons.append("model.leakage_flag")
    if proposal.requires_review:
        reasons.append("model.requires_review")
    reasons.extend("review.note_present" for _ in proposal.review_notes)

    if proposal.primary_organ != candidate.original_item.organ:
        reasons.append("review.organ_disagreement")
    if proposal.task_type != candidate.original_item.task_type:
        reasons.append("review.task_type_disagreement")
    if proposal.primitive != candidate.original_item.primitive:
        reasons.append("review.primitive_disagreement")
    if proposal.question != candidate.original_item.question:
        reasons.append("review.question_change_suggested")
    if proposal.criteria.model_dump(mode="json") != candidate.original_item.criteria.model_dump(mode="json"):
        reasons.append("review.criteria_change_suggested")
    if not reasons:
        reasons.append("review.no_change_suggested")
    return StructuringReviewRecord(
        candidate_id=candidate.candidate_id,
        source_family=candidate.source_family.value,
        status="review_only",
        reasons=sorted(set(reasons)),
        proposal=proposal,
        original_item_id=candidate.original_item.item_id,
    )


def iter_normalized(records: Iterable[Any], *, source_family: str) -> Iterator[CandidateEnvelope]:
    for raw in records:
        if not isinstance(raw, dict):
            raise ValueError("candidate JSONL records must be objects")
        yield normalize_candidate(raw, source_family=source_family)


def structure_candidates(
    candidates: Iterable[CandidateEnvelope],
    provider: StructuringProvider,
    *,
    output_dir: str | Path,
    limit: int | None = None,
    resume: bool = True,
    review_existing: bool = True,
) -> StructuringStats:
    """Structure candidates without ever logging request or response bodies."""

    output = Path(output_dir)
    completed_candidates: set[str] = set()
    if resume:
        review_path = output / "review_queue.jsonl"
        if review_path.exists():
            completed_candidates.update(
                str(record["candidate_id"])
                for record in iter_jsonl(review_path)
                if isinstance(record, dict) and record.get("candidate_id")
            )
        provenance_path = output / "private_provenance.jsonl"
        if provenance_path.exists():
            completed_candidates.update(
                str(record.get("locator", {}).get("candidate_sha256"))
                for record in iter_jsonl(provenance_path)
                if isinstance(record, dict)
                and isinstance(record.get("locator"), dict)
                and record["locator"].get("candidate_sha256")
            )
    inspected = accepted = review = rejected = review_only = provider_errors = normalized = 0
    with (
        AppendOnlyJsonlWriter(output / "items.jsonl", resume=resume, fsync_every=1) as item_writer,
        AppendOnlyJsonlWriter(output / "gold.jsonl", resume=resume, fsync_every=1) as gold_writer,
        AppendOnlyJsonlWriter(output / "private_provenance.jsonl", id_field="item_id", resume=resume, fsync_every=1) as provenance_writer,
        AppendOnlyJsonlWriter(output / "review_queue.jsonl", id_field="candidate_id", resume=resume, fsync_every=1) as review_writer,
    ):
        for candidate in candidates:
            if candidate.candidate_id in completed_candidates:
                continue
            if limit is not None and inspected >= limit:
                break
            inspected += 1
            try:
                proposal = provider.structure(
                    candidate.model_input,
                    source_family=candidate.source_family.value,
                    review_only=candidate.original_item is not None and review_existing,
                )
            except ProviderError as exc:
                if exc.error_code != "local_schema_validation":
                    raise
                failure_audit = getattr(provider, "last_normalization_audit", None)
                if not isinstance(failure_audit, NormalizationAudit):
                    failure_audit = None
                normalized += int(failure_audit is not None and failure_audit.normalized)
                review_writer.append(
                    StructuringReviewRecord(
                        candidate_id=candidate.candidate_id,
                        source_family=candidate.source_family.value,
                        status="rejected",
                        reasons=["provider.local_schema_validation"],
                        original_item_id=candidate.original_item.item_id if candidate.original_item is not None else None,
                        error_summary=list(exc.validation_errors),
                        normalization_audit=(failure_audit if failure_audit is not None and failure_audit.normalized else None),
                        retryable=False,
                    )
                )
                rejected += 1
                provider_errors += 1
                continue
            normalization_audit = getattr(provider, "last_normalization_audit", None)
            if not isinstance(normalization_audit, NormalizationAudit):
                normalization_audit = None
            was_normalized = normalization_audit is not None and normalization_audit.normalized
            normalized += int(was_normalized)
            if candidate.original_item is not None and review_existing:
                if not isinstance(proposal, ExistingItemReview):
                    raise TypeError("review-only provider result must be ExistingItemReview")
                review_record = _review_existing(candidate, proposal)
                if was_normalized:
                    review_record.normalization_audit = normalization_audit
                review_writer.append(review_record)
                review_only += 1
                continue
            if not isinstance(proposal, StructureProposal):
                raise TypeError("structuring provider result must be StructureProposal")
            reasons = _local_reasons(candidate, proposal)
            if reasons:
                status: Literal["review", "rejected"] = "review" if any(
                    reason.startswith(("grade.", "model.requires_review")) for reason in reasons
                ) and not any(reason.startswith(("target.", "model.leakage_flag")) for reason in reasons) else "rejected"
                review_writer.append(
                    StructuringReviewRecord(
                        candidate_id=candidate.candidate_id,
                        source_family=candidate.source_family.value,
                        status=status,
                        reasons=reasons,
                        proposal=proposal,
                        normalization_audit=normalization_audit if was_normalized else None,
                    )
                )
                if status == "review":
                    review += 1
                else:
                    rejected += 1
                continue
            item, gold, provenance = _build_records(
                candidate,
                proposal,
                provider_model=provider.model,
                normalization_audit=normalization_audit,
            )
            validation_reasons = [issue.code for issue in [*validate_item(item), *validate_gold_pair(item, gold)]]
            if validation_reasons:
                review_writer.append(
                    StructuringReviewRecord(
                        candidate_id=candidate.candidate_id,
                        source_family=candidate.source_family.value,
                        status="rejected",
                        reasons=sorted(set(validation_reasons)),
                        proposal=proposal,
                    )
                )
                rejected += 1
                continue
            appended = item_writer.append(item)
            gold_writer.append(gold)
            provenance_writer.append(provenance)
            accepted += int(appended)
    return StructuringStats(inspected, accepted, review, rejected, review_only, provider_errors, normalized)
