"""Explicit, provenance-preserving ingestion for Project Cortex sensory events.

This adapter stores event metadata only. It never opens payload_ref, decodes media,
loads models, or upgrades the event's truth status.
"""
from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Mapping

from .atoms import Atom

SCHEMA_VERSION = "cortex.sensory-event/v1"
_MODALITIES = {"vision", "audio", "text", "touch", "proprioception", "vestibular"}
_TRUTH = {"OFFICIAL", "CONSENSUS", "PLAUSIBLE", "SPECULATIVE", "UNKNOWN"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sensory_event_to_atom(event: Mapping[str, Any]) -> Atom:
    """Validate a Cortex v1 mapping and create one searchable memory atom.

    The deterministic atom ID makes repeated ingestion of the same event idempotent
    in the existing SQLite upsert store. The atom's confidence=1.0 means the event
    envelope was stored as supplied; semantic confidence remains in provenance.
    """
    if not isinstance(event, Mapping):
        raise ValueError("event must be a mapping")
    required = {"event_id", "modality", "observed_at", "source", "producer"}
    missing = required - set(event)
    if missing:
        raise ValueError(f"missing event fields: {', '.join(sorted(missing))}")
    if event.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported Cortex schema version")

    for key in ("event_id", "source", "producer", "observed_at"):
        if not isinstance(event[key], str) or not event[key].strip():
            raise ValueError(f"{key} must be a non-empty string")

    modality = event["modality"]
    if modality not in _MODALITIES:
        raise ValueError(f"unsupported modality: {modality}")
    truth_status = event.get("truth_status", "UNKNOWN")
    if truth_status not in _TRUTH:
        raise ValueError(f"unsupported truth_status: {truth_status}")

    try:
        observed = datetime.fromisoformat(event["observed_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed_at must be an ISO-8601 timestamp") from exc
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise ValueError("observed_at must include a timezone offset")

    confidence = event.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a number between 0 and 1")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be a number between 0 and 1")

    digest = event.get("content_sha256")
    if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
        raise ValueError("content_sha256 must be a lowercase SHA-256 digest")

    payload_ref = event.get("payload_ref")
    if payload_ref is not None:
        if not isinstance(payload_ref, str) or not payload_ref.strip():
            raise ValueError("payload_ref must be a non-empty local relative reference")
        if payload_ref.startswith(("/", "\\\\")) or "://" in payload_ref:
            raise ValueError("payload_ref must be local and relative")

    features = event.get("features", {})
    if not isinstance(features, Mapping):
        raise ValueError("features must be a mapping")

    event_id = event["event_id"]
    candidate_labels: list[str] = []
    raw_candidates = features.get("candidate_tags", [])
    if isinstance(raw_candidates, list):
        for candidate in raw_candidates[:8]:
            if isinstance(candidate, Mapping):
                label = candidate.get("label")
                if isinstance(label, str) and label.strip():
                    candidate_labels.append(label.strip())

    summary = (
        f"Sensory event {event_id}: modality={modality}; "
        f"source={event['source']}; producer={event['producer']}; "
        f"truth_status={truth_status}."
    )
    if candidate_labels:
        summary += " Unverified model candidate tags: " + ", ".join(candidate_labels) + "."

    provenance = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "observed_at": event["observed_at"],
        "source": event["source"],
        "producer": event["producer"],
        "truth_status": truth_status,
        "event_confidence": confidence,
        "content_sha256": digest,
        "payload_ref": payload_ref,
        "feature_keys": sorted(str(key) for key in features.keys()),
        "candidate_tags_are_unverified": bool(candidate_labels),
    }
    metadata = {
        "kind": "cortex_sensory_event",
        "event_id": event_id,
        "truth_status": truth_status,
        "candidate_tags": candidate_labels,
        "payload_not_loaded": True,
    }
    return Atom(
        atom_id=f"cortex:{event_id}",
        content=summary,
        modality=modality,
        confidence=1.0,
        source_session=event_id,
        timestamp=observed,
        provenance=provenance,
        metadata=metadata,
    )
