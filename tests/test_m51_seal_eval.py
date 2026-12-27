"""Named synthetic M5.1 seal and evaluation checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_contract import SealError
from credit_risk.held_out_evaluation.m51_seal import (
    SealStore,
    build_partition,
    consume_verified,
    finalize_inventory,
    publish_partition,
    verify_seal,
)


def _scores(n: int = 3):
    keys = [f"SYN-S-{i}" for i in range(n)]
    scores = {
        "F": [(-1.0 + i * 0.1, 0.004 + i * 0.002) for i in range(n)],
        "C": [(-1.0 + i * 0.1, 0.005 + i * 0.002) for i in range(n)],
        "R": [(-0.8 + i * 0.1, 0.006 + i * 0.002) for i in range(n)],
    }
    exposure = [{"entry_upb": "100.00"} for _ in range(n)]
    return keys, scores, exposure


def _publish(tmp_path: Path):
    store = SealStore(root=tmp_path / "seal")
    keys, scores, exposure = _scores()
    partition = build_partition(
        month="2021-01",
        recipe="RCS-01",
        launch=2019,
        keys=keys,
        scores=scores,
        exposure=exposure,
    )
    digest = publish_partition(store, partition)
    inventory = finalize_inventory(
        store,
        input_identity="in",
        code_identity="code",
        recipe_fingerprint="recipe",
        settings_fingerprint="settings",
        calendar_fingerprint="cal",
        seed=42,
        request_plan_digest="plan",
        policy_fingerprint="policy",
        payoffs_fingerprint="pay",
    )
    return store, digest, inventory, partition


def test_verify_and_consume_same_bytes(tmp_path: Path) -> None:
    store, digest, inventory, _ = _publish(tmp_path)
    verified = verify_seal(
        store,
        external_inventory_digest=inventory["digest"],
        external_partition_digests={"2021-01|RCS-01": digest},
        expected_config_digest=inventory["digest"],
        observed_config_digest=inventory["digest"],
    )
    blob = consume_verified(store, "2021-01|RCS-01", digest)
    assert blob == verified["2021-01|RCS-01"]


def test_missing_skips_rejected() -> None:
    keys, scores, exposure = _scores()
    with pytest.raises(SealError):
        build_partition(
            month="2021-01",
            recipe="RCS-01",
            launch=2019,
            keys=keys,
            scores=scores,
            exposure=exposure,
            skip_flags=True,
        )


def test_corruption_pins_and_mutation(tmp_path: Path) -> None:
    store, digest, inventory, partition = _publish(tmp_path)
    path = store.partition_path("2021-01", "RCS-01")
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest=inventory["digest"],
            external_partition_digests={"2021-01|RCS-01": digest},
            expected_config_digest=inventory["digest"],
            observed_config_digest=inventory["digest"],
        )

    store, digest, inventory, partition = _publish(tmp_path / "b")
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest="0" * 64,
            external_partition_digests={"2021-01|RCS-01": digest},
            expected_config_digest=inventory["digest"],
            observed_config_digest=inventory["digest"],
        )
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest=inventory["digest"],
            external_partition_digests={"2021-01|RCS-01": digest},
            expected_config_digest=inventory["digest"],
            observed_config_digest="stale",
        )

    store, digest, inventory, partition = _publish(tmp_path / "c")
    verify_seal(
        store,
        external_inventory_digest=inventory["digest"],
        external_partition_digests={"2021-01|RCS-01": digest},
        expected_config_digest=inventory["digest"],
        observed_config_digest=inventory["digest"],
    )
    mutated = store.partition_path("2021-01", "RCS-01")
    payload = json.loads(mutated.read_text(encoding="utf-8"))
    payload["h6"]["absolute_risk_limit"]["C_R"][0]["band"] = "far_above"
    mutated.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SealError):
        consume_verified(store, "2021-01|RCS-01", digest)


def test_incomplete_publication_and_row_count_alone(tmp_path: Path) -> None:
    store = SealStore(root=tmp_path / "seal")
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest="x",
            external_partition_digests={},
            expected_config_digest="x",
            observed_config_digest="x",
        )
    store, digest, inventory, partition = _publish(tmp_path / "d")
    # Matching n without matching bytes must fail.
    path = store.partition_path("2021-01", "RCS-01")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["rows"][0]["entry_upb"] = "101.00"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert payload["n"] == partition["n"]
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest=inventory["digest"],
            external_partition_digests={"2021-01|RCS-01": digest},
            expected_config_digest=inventory["digest"],
            observed_config_digest=inventory["digest"],
        )


def test_forged_internal_resealing(tmp_path: Path) -> None:
    store, digest, inventory, _ = _publish(tmp_path)
    store.inventory = {**inventory, "seed": 7}
    with pytest.raises(SealError):
        verify_seal(
            store,
            external_inventory_digest=inventory["digest"],
            external_partition_digests={"2021-01|RCS-01": digest},
            expected_config_digest=inventory["digest"],
            observed_config_digest=inventory["digest"],
        )
