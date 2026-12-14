"""Tests for explicit Project Cortex sensory-event memory ingestion."""
from __future__ import annotations

import pytest

from senses_memory import MemoryAgent
from senses_memory.sensory import sensory_event_to_atom


def event(**overrides: object) -> dict:
    value = {
        "schema_version": "cortex.sensory-event/v1",
        "event_id": "eyes-001",
        "modality": "vision",
        "observed_at": "2026-12-14T12:00:00Z",
        "source": "local-camera:front",
        "producer": "lewm/0.1",
        "truth_status": "UNKNOWN",
        "confidence": None,
        "content_sha256": "a" * 64,
        "payload_ref": "frames/001.bin",
        "features": {"representation": "lewm_latent", "latent": [0.1, 0.2]},
    }
    value.update(overrides)
    return value


def test_event_atom_preserves_provenance_without_copying_latent_payload() -> None:
    atom = sensory_event_to_atom(event())

    assert atom.atom_id == "cortex:eyes-001"
    assert atom.modality == "vision"
    assert atom.provenance["truth_status"] == "UNKNOWN"
    assert atom.provenance["event_confidence"] is None
    assert atom.provenance["content_sha256"] == "a" * 64
    assert atom.provenance["payload_ref"] == "frames/001.bin"
    assert atom.provenance["feature_keys"] == ["latent", "representation"]
    assert "[0.1, 0.2]" not in atom.content
    assert atom.metadata["payload_not_loaded"] is True


def test_model_candidate_tags_are_labeled_unverified() -> None:
    atom = sensory_event_to_atom(
        event(
            modality="audio",
            features={"candidate_tags": [{"label": "speech", "probability": 0.9}]},
        )
    )

    assert "Unverified model candidate tags: speech" in atom.content
    assert atom.metadata["candidate_tags"] == ["speech"]
    assert atom.provenance["candidate_tags_are_unverified"] is True


def test_invalid_truth_status_and_timestamp_are_rejected() -> None:
    with pytest.raises(ValueError, match="truth_status"):
        sensory_event_to_atom(event(truth_status="VERIFIED"))
    with pytest.raises(ValueError, match="timezone"):
        sensory_event_to_atom(event(observed_at="2026-12-14T12:00:00"))


def test_invalid_payload_reference_and_digest_are_rejected() -> None:
    with pytest.raises(ValueError, match="local and relative"):
        sensory_event_to_atom(event(payload_ref="https://example.invalid/frame"))
    with pytest.raises(ValueError, match="SHA-256"):
        sensory_event_to_atom(event(content_sha256="bad"))


def test_memory_agent_ingestion_is_explicit_and_idempotent() -> None:
    agent = MemoryAgent(db_path=":memory:", max_levels=2)
    first = agent.on_sensory_event(event())
    second = agent.on_sensory_event(event())

    assert first.atom_id == second.atom_id
    assert len([a for a in agent.hierarchy.atoms if a == first.atom_id]) == 1
    assert agent.hierarchy.atoms[first.atom_id].provenance["event_id"] == "eyes-001"
    agent.close()
