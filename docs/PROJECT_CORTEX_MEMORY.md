# Project Cortex memory adapter

The `senses_memory.sensory.sensory_event_to_atom()` adapter translates one
`cortex.sensory-event/v1` mapping into a searchable hierarchical-memory atom.
`MemoryAgent.on_sensory_event()` is an explicit opt-in write; normal memory
operations do not automatically ingest sensory events.

## Preservation rules

- Event ID, timestamp, modality, source, producer, truth status, optional
  confidence, content digest, and payload reference are retained in provenance.
- The referenced media payload is never opened, copied, or decoded.
- Latent arrays and large feature vectors are not copied into the memory atom.
  Only feature names and up to eight unverified candidate labels are retained.
- Model candidate labels are explicitly described as unverified.
- A model event remains `UNKNOWN`; the adapter rejects `VERIFIED` as a truth status.
- The atom ID is deterministic (`cortex:{event_id}`) so repeated ingestion
  upserts the same memory record rather than creating duplicates.

The atom's `confidence=1.0` denotes successful storage of the supplied event
envelope, not confidence that its sensory content is true. The event's own
confidence value (including `None`) is retained separately as
`provenance.event_confidence`.

## Example

```python
from senses_memory import MemoryAgent

agent = MemoryAgent(db_path="cortex-memory.sqlite")
atom = agent.on_sensory_event(event.to_dict())  # explicit opt-in write
agent.close()
```

This is a memory adapter, not an automatic retention policy. Callers remain
responsible for authorization, consent, retention windows, and deletion requests.
