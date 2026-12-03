import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class QBEEEngine:
    """
    Quarantined Behaviour Evolution Engine.

    Maintains behaviour profiles using lifetime and rolling anomaly
    statistics. Recovery returns isolated profiles to candidate.
    Trusted promotion always requires explicit human approval.
    """

    VALID_STATES = {"candidate", "isolated", "trusted"}

    def __init__(
        self,
        min_observations: int = 20,
        max_anomaly_rate: float = 0.10,
        rolling_window: int = 100,
        recovery_min_observations: int | None = None,
    ):
        if (
            not isinstance(min_observations, int)
            or isinstance(min_observations, bool)
            or min_observations < 1
        ):
            raise ValueError("min_observations must be a positive integer.")

        if (
            not isinstance(max_anomaly_rate, (int, float))
            or isinstance(max_anomaly_rate, bool)
            or not 0 <= max_anomaly_rate <= 1
        ):
            raise ValueError("max_anomaly_rate must be between 0 and 1.")

        if (
            not isinstance(rolling_window, int)
            or isinstance(rolling_window, bool)
            or rolling_window < min_observations
        ):
            raise ValueError(
                "rolling_window must be an integer greater than or equal "
                "to min_observations."
            )

        if recovery_min_observations is None:
            recovery_min_observations = min_observations

        if (
            not isinstance(recovery_min_observations, int)
            or isinstance(recovery_min_observations, bool)
            or recovery_min_observations < 1
            or recovery_min_observations > rolling_window
        ):
            raise ValueError(
                "recovery_min_observations must be between 1 and "
                "rolling_window."
            )

        self.min_observations = min_observations
        self.max_anomaly_rate = float(max_anomaly_rate)
        self.rolling_window = rolling_window
        self.recovery_min_observations = recovery_min_observations
        self.registry = {}

    @staticmethod
    def _timestamp(value=None):
        if value is None:
            return datetime.now(timezone.utc).isoformat()

        parsed = pd.Timestamp(value)

        if pd.isna(parsed):
            raise ValueError("timestamp must be valid.")

        if parsed.tzinfo is None:
            parsed = parsed.tz_localize("UTC")
        else:
            parsed = parsed.tz_convert("UTC")

        return parsed.isoformat()

    def _rolling_stats(self, profile):
        recent = profile["recent_observations"]
        count = len(recent)
        anomalous = sum(recent)

        rate = anomalous / count if count else 0.0

        return {
            "rolling_observations": count,
            "rolling_anomalous_observations": anomalous,
            "rolling_anomaly_rate": rate,
        }

    def _transition(self, behavior_id, new_status, timestamp, reason, actor=None):
        profile = self.registry[behavior_id]
        old_status = profile["status"]

        if old_status == new_status:
            return

        event = {
            "from_status": old_status,
            "to_status": new_status,
            "timestamp": timestamp,
            "reason": reason,
            "actor": actor,
            "profile_version": profile["version"] + 1,
        }

        profile["status"] = new_status
        profile["version"] += 1
        profile["last_transition_at"] = timestamp
        profile["review_reason"] = reason
        profile["transition_history"].append(event)

    def _snapshot(self, behavior_id):
        profile = self.registry[behavior_id]

        lifetime_rate = (
            profile["anomalous_observations"] / profile["observations"]
        )

        rolling = self._rolling_stats(profile)

        eligible = (
            profile["status"] == "candidate"
            and profile["observations"] >= self.min_observations
            and rolling["rolling_observations"] >= self.min_observations
            and rolling["rolling_anomaly_rate"] <= self.max_anomaly_rate
        )

        return {
            "behavior_id": behavior_id,
            "status": profile["status"],
            "version": profile["version"],
            "observations": profile["observations"],
            "anomalous_observations": profile["anomalous_observations"],
            "anomaly_rate": lifetime_rate,
            "lifetime_anomaly_rate": lifetime_rate,
            **rolling,
            "eligible_for_review": eligible,
            "first_seen": profile["first_seen"],
            "last_seen": profile["last_seen"],
            "last_transition_at": profile["last_transition_at"],
            "reviewer": profile["reviewer"],
            "review_reason": profile["review_reason"],
        }

    def process_observation(
        self,
        behavior_id: str,
        is_anomaly: bool,
        timestamp=None,
    ) -> dict:
        """Record an observation and evaluate the behaviour state."""

        if not isinstance(behavior_id, str) or not behavior_id.strip():
            raise ValueError("behavior_id must be a non-empty string.")

        if not isinstance(is_anomaly, bool):
            raise TypeError("is_anomaly must be a boolean.")

        behavior_id = behavior_id.strip()
        observed_at = self._timestamp(timestamp)

        if behavior_id not in self.registry:
            initial_status = "isolated" if is_anomaly else "candidate"

            self.registry[behavior_id] = {
                "status": initial_status,
                "version": 1,
                "observations": 0,
                "anomalous_observations": 0,
                "recent_observations": [],
                "first_seen": observed_at,
                "last_seen": observed_at,
                "last_transition_at": observed_at,
                "reviewer": None,
                "review_reason": "Initial anomalous observation."
                if is_anomaly
                else "Initial normal observation.",
                "transition_history": [
                    {
                        "from_status": None,
                        "to_status": initial_status,
                        "timestamp": observed_at,
                        "reason": "Initial anomalous observation."
                        if is_anomaly
                        else "Initial normal observation.",
                        "actor": "system",
                        "profile_version": 1,
                    }
                ],
                "review_history": [],
            }

        profile = self.registry[behavior_id]

        profile["observations"] += 1
        profile["anomalous_observations"] += int(is_anomaly)
        profile["last_seen"] = observed_at

        profile["recent_observations"].append(is_anomaly)

        if len(profile["recent_observations"]) > self.rolling_window:
            profile["recent_observations"] = (
                profile["recent_observations"][-self.rolling_window:]
            )

        rolling = self._rolling_stats(profile)
        enough_for_detection = (
            rolling["rolling_observations"] >= self.min_observations
        )

        if (
            profile["status"] in {"candidate", "trusted"}
            and enough_for_detection
            and rolling["rolling_anomaly_rate"] > self.max_anomaly_rate
        ):
            self._transition(
                behavior_id,
                "isolated",
                observed_at,
                "Recent anomaly rate exceeded the configured threshold.",
            )

        elif (
            profile["status"] == "isolated"
            and rolling["rolling_observations"]
            >= self.recovery_min_observations
            and rolling["rolling_anomaly_rate"] <= self.max_anomaly_rate
        ):
            self._transition(
                behavior_id,
                "candidate",
                observed_at,
                "Recent behaviour improved; returned to candidate for "
                "continued observation.",
            )

        return self._snapshot(behavior_id)

    def approve_behavior(self, behavior_id: str, reviewer: str) -> dict:
        """Promote an eligible candidate following human approval."""

        if behavior_id not in self.registry:
            raise KeyError(f"Unknown behaviour: {behavior_id}")

        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("A reviewer name or identifier is required.")

        profile = self.registry[behavior_id]
        snapshot = self._snapshot(behavior_id)

        if profile["status"] == "trusted":
            raise ValueError("Behaviour is already trusted.")

        if profile["observations"] < self.min_observations:
            raise ValueError("Insufficient observations for approval.")

        if (
            snapshot["rolling_observations"] < self.min_observations
            or snapshot["rolling_anomaly_rate"] > self.max_anomaly_rate
        ):
            raise ValueError("Anomaly rate is too high for approval.")

        if profile["status"] != "candidate":
            raise ValueError(
                "Only candidate behaviour can be approved. "
                "Isolated behaviour must recover first."
            )

        reviewer = reviewer.strip()
        reviewed_at = self._timestamp()

        profile["reviewer"] = reviewer
        profile["review_reason"] = "Explicit human approval."

        profile["review_history"].append({
            "action": "approved",
            "reviewer": reviewer,
            "timestamp": reviewed_at,
            "reason": "Explicit human approval.",
        })

        self._transition(
            behavior_id,
            "trusted",
            reviewed_at,
            "Explicit human approval.",
            actor=reviewer,
        )

        return self._snapshot(behavior_id)

    def reject_behavior(
        self,
        behavior_id: str,
        reviewer: str,
        reason: str,
    ) -> dict:
        """Record a human rejection and isolate the behaviour."""

        if behavior_id not in self.registry:
            raise KeyError(f"Unknown behaviour: {behavior_id}")

        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("A reviewer name or identifier is required.")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A rejection reason is required.")

        reviewer = reviewer.strip()
        reason = reason.strip()
        reviewed_at = self._timestamp()

        profile = self.registry[behavior_id]
        profile["reviewer"] = reviewer
        profile["review_reason"] = reason

        profile["review_history"].append({
            "action": "rejected",
            "reviewer": reviewer,
            "timestamp": reviewed_at,
            "reason": reason,
        })

        self._transition(
            behavior_id,
            "isolated",
            reviewed_at,
            reason,
            actor=reviewer,
        )

        return self._snapshot(behavior_id)

    def get_profile(self, behavior_id: str) -> dict:
        """Return a snapshot and audit history for one profile."""

        if behavior_id not in self.registry:
            raise KeyError(f"Unknown behaviour: {behavior_id}")

        result = self._snapshot(behavior_id)
        result["transition_history"] = deepcopy(
            self.registry[behavior_id]["transition_history"]
        )
        result["review_history"] = deepcopy(
            self.registry[behavior_id]["review_history"]
        )

        return result

    def get_transition_history(self, behavior_id=None) -> list:
        """Return transition events, optionally for one profile."""

        if behavior_id is not None:
            if behavior_id not in self.registry:
                raise KeyError(f"Unknown behaviour: {behavior_id}")

            profiles = [behavior_id]
        else:
            profiles = list(self.registry)

        events = []

        for profile_id in profiles:
            for event in self.registry[profile_id]["transition_history"]:
                events.append({
                    "behavior_id": profile_id,
                    **deepcopy(event),
                })

        return sorted(events, key=lambda item: item["timestamp"])

    def save_registry(self, path: str | Path) -> None:
        """Save profiles, configuration and audit histories as JSON."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "configuration": {
                "min_observations": self.min_observations,
                "max_anomaly_rate": self.max_anomaly_rate,
                "rolling_window": self.rolling_window,
                "recovery_min_observations": (
                    self.recovery_min_observations
                ),
            },
            "behaviours": self.registry,
        }

        output_path.write_text(
            json.dumps(payload, indent=4),
            encoding="utf-8",
        )
