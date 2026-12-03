import json
import pytest

from src.qbee.engine import QBEEEngine


def test_new_normal_behavior_starts_as_candidate():
    engine = QBEEEngine()
    result = engine.process_observation("service-A", False)

    assert result["status"] == "candidate"
    assert result["observations"] == 1


def test_new_anomalous_behavior_starts_isolated():
    engine = QBEEEngine()
    result = engine.process_observation("service-B", True)

    assert result["status"] == "isolated"


def test_observation_counts_increase():
    engine = QBEEEngine(min_observations=5)

    engine.process_observation("service-A", False)
    result = engine.process_observation("service-A", False)

    assert result["observations"] == 2
    assert result["anomalous_observations"] == 0


def test_candidate_becomes_eligible_for_review():
    engine = QBEEEngine(min_observations=3, max_anomaly_rate=0.1)

    for _ in range(3):
        result = engine.process_observation("service-A", False)

    assert result["status"] == "candidate"
    assert result["eligible_for_review"] is True


def test_approval_requires_minimum_observations():
    engine = QBEEEngine(min_observations=3)
    engine.process_observation("service-A", False)

    with pytest.raises(ValueError, match="Insufficient observations"):
        engine.approve_behavior("service-A", "reviewer-1")


def test_human_approval_promotes_candidate():
    engine = QBEEEngine(min_observations=2)

    engine.process_observation("service-A", False)
    engine.process_observation("service-A", False)

    result = engine.approve_behavior("service-A", "reviewer-1")

    assert result["status"] == "trusted"
    assert engine.registry["service-A"]["reviewer"] == "reviewer-1"


def test_high_anomaly_rate_moves_candidate_to_isolated():
    engine = QBEEEngine(min_observations=3, max_anomaly_rate=0.1)

    engine.process_observation("service-A", False)
    engine.process_observation("service-A", True)
    result = engine.process_observation("service-A", True)

    assert result["status"] == "isolated"


def test_high_anomaly_rate_prevents_approval():
    engine = QBEEEngine(min_observations=2, max_anomaly_rate=0.1)

    engine.process_observation("service-A", False)
    engine.process_observation("service-A", True)

    with pytest.raises(ValueError, match="Anomaly rate"):
        engine.approve_behavior("service-A", "reviewer-1")


def test_trusted_behavior_can_be_isolated_again():
    engine = QBEEEngine(min_observations=2, max_anomaly_rate=0.1)

    engine.process_observation("service-A", False)
    engine.process_observation("service-A", False)
    engine.approve_behavior("service-A", "reviewer-1")

    engine.process_observation("service-A", True)
    result = engine.process_observation("service-A", True)

    assert result["status"] == "isolated"


def test_rejection_keeps_behavior_isolated():
    engine = QBEEEngine()
    engine.process_observation("service-A", False)

    result = engine.reject_behavior(
        "service-A",
        "reviewer-1",
        "Unexpected communication pattern",
    )

    assert result["status"] == "isolated"


def test_empty_behavior_id_is_rejected():
    engine = QBEEEngine()

    with pytest.raises(ValueError, match="behavior_id"):
        engine.process_observation("", False)


def test_non_boolean_anomaly_flag_is_rejected():
    engine = QBEEEngine()

    with pytest.raises(TypeError, match="boolean"):
        engine.process_observation("service-A", 1)


def test_unknown_behavior_raises_error():
    engine = QBEEEngine()

    with pytest.raises(KeyError, match="Unknown behaviour"):
        engine.get_profile("unknown")


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        QBEEEngine(min_observations=0)

    with pytest.raises(ValueError):
        QBEEEngine(max_anomaly_rate=1.5)


def test_registry_is_saved_as_json(tmp_path):
    engine = QBEEEngine()
    engine.process_observation("service-A", False)

    output = tmp_path / "qbee_registry.json"
    engine.save_registry(output)

    saved = json.loads(output.read_text(encoding="utf-8"))

    assert "service-A" in saved["behaviours"]
    assert saved["behaviours"]["service-A"]["status"] == "candidate"

# QBEE v2 tests

def test_isolated_behavior_recovers_to_candidate():
    engine = QBEEEngine(
        min_observations=3,
        max_anomaly_rate=0.34,
        rolling_window=3,
        recovery_min_observations=3,
    )

    for value in [False, False, True, True]:
        result = engine.process_observation("service-A", value)

    assert result["status"] == "isolated"

    engine.process_observation("service-A", False)
    result = engine.process_observation("service-A", False)

    assert result["status"] == "candidate"


def test_recovery_never_promotes_directly_to_trusted():
    engine = QBEEEngine(
        min_observations=2,
        max_anomaly_rate=0.5,
        rolling_window=2,
        recovery_min_observations=2,
    )

    engine.process_observation("service-A", True)
    engine.process_observation("service-A", False)
    result = engine.process_observation("service-A", False)

    assert result["status"] == "candidate"
    assert result["status"] != "trusted"


def test_rolling_window_is_bounded():
    engine = QBEEEngine(
        min_observations=2,
        rolling_window=3,
    )

    for value in [False, False, False, True, True]:
        result = engine.process_observation("service-A", value)

    assert result["rolling_observations"] == 3
    assert result["rolling_anomalous_observations"] == 2
    assert result["rolling_anomaly_rate"] == pytest.approx(2 / 3)


def test_lifetime_and_rolling_rates_are_separate():
    engine = QBEEEngine(
        min_observations=2,
        max_anomaly_rate=0.5,
        rolling_window=2,
    )

    for value in [True, False, False]:
        result = engine.process_observation("service-A", value)

    assert result["lifetime_anomaly_rate"] == pytest.approx(1 / 3)
    assert result["rolling_anomaly_rate"] == 0.0


def test_transition_history_records_state_changes():
    engine = QBEEEngine(
        min_observations=3,
        max_anomaly_rate=0.34,
        rolling_window=3,
        recovery_min_observations=3,
    )

    for value in [False, False, True, True, False, False]:
        engine.process_observation("service-A", value)

    history = engine.get_transition_history("service-A")

    statuses = [
        event["to_status"]
        for event in history
    ]

    assert statuses == ["candidate", "isolated", "candidate"]


def test_profile_version_increases_on_transitions():
    engine = QBEEEngine(
        min_observations=3,
        max_anomaly_rate=0.34,
        rolling_window=3,
        recovery_min_observations=3,
    )

    for value in [False, False, True, True, False, False]:
        result = engine.process_observation("service-A", value)

    assert result["version"] == 3


def test_transition_history_contains_reasons_and_timestamps():
    engine = QBEEEngine()
    engine.process_observation("service-A", False)

    history = engine.get_transition_history("service-A")

    assert len(history) == 1
    assert history[0]["from_status"] is None
    assert history[0]["to_status"] == "candidate"
    assert history[0]["timestamp"]
    assert history[0]["reason"]


def test_human_review_is_recorded():
    engine = QBEEEngine(min_observations=2)

    engine.process_observation("service-A", False)
    engine.process_observation("service-A", False)
    engine.approve_behavior("service-A", "reviewer-1")

    profile = engine.get_profile("service-A")

    assert len(profile["review_history"]) == 1
    assert profile["review_history"][0]["action"] == "approved"
    assert profile["review_history"][0]["reviewer"] == "reviewer-1"


def test_isolated_behavior_cannot_be_approved_directly():
    engine = QBEEEngine(min_observations=2)

    engine.process_observation("service-A", True)
    engine.process_observation("service-A", True)

    with pytest.raises(ValueError, match="Anomaly rate"):
        engine.approve_behavior("service-A", "reviewer-1")


def test_recovery_requires_sustained_normal_observations():
    engine = QBEEEngine(
        min_observations=3,
        max_anomaly_rate=0.1,
        rolling_window=5,
        recovery_min_observations=3,
    )

    engine.process_observation("service-A", True)

    for _ in range(2):
        result = engine.process_observation("service-A", False)

    assert result["status"] == "isolated"

    for _ in range(4):
        result = engine.process_observation("service-A", False)

    assert result["status"] == "candidate"


def test_invalid_rolling_window_is_rejected():
    with pytest.raises(ValueError, match="rolling_window"):
        QBEEEngine(min_observations=5, rolling_window=4)


def test_invalid_recovery_window_is_rejected():
    with pytest.raises(ValueError, match="recovery_min_observations"):
        QBEEEngine(
            min_observations=2,
            rolling_window=5,
            recovery_min_observations=6,
        )


def test_registry_saves_v2_configuration_and_history(tmp_path):
    engine = QBEEEngine(
        min_observations=2,
        rolling_window=5,
        recovery_min_observations=2,
    )

    engine.process_observation("service-A", False)

    output = tmp_path / "qbee_v2_registry.json"
    engine.save_registry(output)

    saved = json.loads(output.read_text(encoding="utf-8"))

    assert saved["configuration"]["rolling_window"] == 5
    assert saved["configuration"]["recovery_min_observations"] == 2
    assert "transition_history" in saved["behaviours"]["service-A"]


def test_rejection_is_recorded_in_review_history():
    engine = QBEEEngine()
    engine.process_observation("service-A", False)

    engine.reject_behavior(
        "service-A",
        "reviewer-1",
        "Unexpected communication pattern",
    )

    profile = engine.get_profile("service-A")

    assert profile["status"] == "isolated"
    assert profile["review_history"][0]["action"] == "rejected"
    assert profile["review_history"][0]["reason"] == (
        "Unexpected communication pattern"
    )
