# QBEE - Quarantined Behaviour Evolution Engine

QBEE manages observed network behaviour profiles using three states:

Candidate:
A behaviour profile that has not been approved as trusted. It may become eligible for human review after satisfying observation and anomaly-rate requirements.

Isolated:
A behaviour profile that exceeds configured anomaly thresholds or is rejected during review. It is not trusted.

Trusted:
A profile explicitly approved by a human reviewer.

QBEE tracks:
- Observation counts.
- Lifetime anomaly counts.
- Lifetime anomaly rates.
- Rolling anomaly statistics.
- Profile versions.
- State transition history.
- Human review history.

Recovery:
An isolated profile may return to candidate when its recent behaviour satisfies the configured recovery criteria.

Human approval:
Recovery never automatically promotes a profile to trusted. Trusted promotion requires explicit human approval.

Security boundary:
The knowledge assistant may explain profile history and provide supporting cybersecurity information. It must not independently change QBEE states, approve profiles, or modify anomaly scores.