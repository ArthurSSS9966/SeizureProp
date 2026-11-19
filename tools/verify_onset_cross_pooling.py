"""Independently verify cross-pooling readouts without replaying old encoders."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

import run_onset_cross_pooling as study


REFIT_TOLERANCE = 1e-9
AP_TOLERANCE = 1e-12
GRID = [0.01, 0.1, 1.0, 10.0]


def ap(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute threshold-group AP independently, retaining exact score ties."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    assert labels.ndim == scores.ndim == 1 and labels.shape == scores.shape
    assert len(labels) > 0 and np.isfinite(scores).all()
    assert np.isin(labels, [0, 1]).all() and labels.sum() > 0
    order = np.argsort(-scores, kind="stable")
    ordered_labels, ordered_scores = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(scores) - 1]
    positives = ordered_labels.cumsum()[ends]
    increments = np.diff(np.r_[0, positives])
    return float(np.sum(increments * positives / (ends + 1)) / labels.sum())


def vectors(saved: dict, arm: str) -> np.ndarray:
    """Construct E/F independently from immutable float32 sequence caches."""
    assert arm in ("E", "F")
    pieces = []
    bins = saved["support"]["bins"]
    for field in ("learned", "physical"):
        sequence = saved[field]
        use_global = (field == "learned" and arm == "E") or (
            field == "physical" and arm == "F"
        )
        if use_global:
            selected = [sequence[:, 0], sequence[:, -1], sequence.mean(dim=1)]
        else:
            selected = [
                sequence[:, indices].mean(dim=1)
                if indices else torch.zeros_like(sequence[:, 0])
                for indices in bins
            ]
        pieces.extend(value.numpy().astype(np.float64) for value in selected)
    flags = np.tile([bool(indices) for indices in bins], (len(saved["labels"]), 1))
    result = np.concatenate([*pieces, flags], axis=1)
    assert result.shape == (len(saved["labels"]), 414)
    assert np.isfinite(result).all()
    return result


def refit(
    data: dict, rows: list[dict], arm: str, c: float
) -> tuple[StandardScaler, LogisticRegression]:
    """Refit a patient-weighted scaler and classifier using only fitting rows."""
    x = np.concatenate([vectors(data[row["recording"]], arm) for row in rows])
    y = np.concatenate([data[row["recording"]]["labels"].numpy() for row in rows])
    people = np.concatenate([
        [row["patient"]] * len(data[row["recording"]]["labels"]) for row in rows
    ])
    weights = np.ones(len(y), dtype=np.float64)
    for patient in np.unique(people):
        members = people == patient
        weights[members] = 1.0 / np.count_nonzero(members)
    weights *= len(weights) / weights.sum()
    assert set(np.unique(y)) == {0, 1}
    model = LogisticRegression(
        C=c, class_weight="balanced", solver="lbfgs", max_iter=5000,
        tol=1e-8, random_state=20261024,
    )
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        scaler = StandardScaler().fit(x, sample_weight=weights)
        model.fit(scaler.transform(x), y, sample_weight=weights)
    assert int(model.n_iter_[0]) < 5000
    # An independent moment reduction also checks the weighted-scaler contract.
    mean = np.average(x, axis=0, weights=weights)
    variance = np.average((x - mean) ** 2, axis=0, weights=weights)
    np.testing.assert_allclose(scaler.mean_, mean, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(scaler.var_, variance, atol=1e-10, rtol=1e-10)
    return scaler, model


def verify_saved_events(events: list[dict], rows: list[dict]) -> int:
    """Check saved prediction membership and AP without refitting old models."""
    expected = {row["recording"]: row for row in rows}
    assert len(expected) == len(rows) == len(events)
    assert {event["recording"] for event in events} == set(expected)
    for event in events:
        row = expected[event["recording"]]
        assert event["patient"] == row["patient"]
        assert event["y"] == row["onset_target"]
        value = ap(np.asarray(event["y"]), np.asarray(event["logits"]))
        assert abs(value - event["AP"]) < AP_TOLERANCE
    return len(events)


def verify_events(
    data: dict, rows: list[dict], arm: str, scaler: StandardScaler,
    model: LogisticRegression, saved_events: list[dict],
) -> int:
    count = verify_saved_events(saved_events, rows)
    for event in saved_events:
        scores = model.decision_function(
            scaler.transform(vectors(data[event["recording"]], arm))
        )
        np.testing.assert_allclose(
            scores, event["logits"], atol=REFIT_TOLERANCE, rtol=REFIT_TOLERANCE
        )
        assert abs(ap(np.asarray(event["y"]), scores) - event["AP"]) < AP_TOLERANCE
    return count


def patient_scores(events: list[dict]) -> dict[str, float]:
    groups = defaultdict(list)
    for event in events:
        groups[event["patient"]].append(
            ap(np.asarray(event["y"]), np.asarray(event["logits"]))
        )
    return {patient: float(np.mean(values)) for patient, values in sorted(groups.items())}


def macro(events: list[dict]) -> float:
    return float(np.mean(list(patient_scores(events).values())))


def verify_cache(data: dict, rows: list[dict], roles: dict) -> None:
    """Verify cache identity and temporal support from the source manifest."""
    assert len(rows) == len({row["recording"] for row in rows})
    assert set(data) == {row["recording"] for row in rows}
    assert {row["patient"] for row in rows} == set(roles["train"] + roles["validation"])
    assert not {row["patient"] for row in rows}.intersection(roles["test"])
    for row in rows:
        saved = data[row["recording"]]
        assert saved["patient"] == row["patient"] and saved["names"] == row["names"]
        assert saved["labels"].tolist() == row["onset_target"]
        assert len(saved["labels"]) == len(row["names"]) == row["channels"]
        first = math.ceil(row["onset_seconds"] * 256)
        last = min(math.floor(row["offset_seconds"] * 256), first + 2560)
        count = (last - first - 256) // 128 + 1
        assert count >= 1 and 0 <= first < last <= row["samples"]
        ends = first + 256 + 128 * np.arange(count)
        relative = (ends - first) / 256
        bins = [
            np.flatnonzero((relative > lower) & (relative <= upper)).tolist()
            for lower, upper in ((0, 1), (1, 3), (3, 10))
        ]
        expected_support = dict(
            start=first, stop=last, windows=count, bins=bins,
            window_end_samples=ends.tolist(),
            onset_rounding_seconds=first / 256 - row["onset_seconds"],
        )
        assert saved["support"] == expected_support
        assert ends[-1] <= last
        for field, width in (("learned", 128), ("physical", 9)):
            value = saved[field]
            assert value.device.type == "cpu" and value.dtype == torch.float32
            assert tuple(value.shape) == (row["channels"], count, width)
            assert torch.isfinite(value).all().item()


def verify_summary(aggregate: dict[str, list[dict]], protocol_hash: str) -> None:
    summary = study.read(study.OUT / "summary.json")
    assert summary["protocol_hash"] == protocol_hash
    assert set(summary["results"]) == set(aggregate)
    scores = {key: patient_scores(events) for key, events in aggregate.items()}
    people = sorted(scores["A"])
    assert all(sorted(values) == people for values in scores.values())
    values = {key: np.array([group[p] for p in people]) for key, group in scores.items()}
    for key, group in scores.items():
        reported = summary["results"][key]
        assert set(reported["patient_AP"]) == set(people)
        assert reported["event_fold_instances"] == len(aggregate[key])
        assert abs(reported["patient_macro_AP"] - values[key].mean()) < AP_TOLERANCE
        np.testing.assert_allclose(
            [reported["patient_AP"][p] for p in people], [group[p] for p in people],
            atol=AP_TOLERANCE, rtol=0,
        )
    differences = {}
    for source in ("target", "mixed"):
        c, d, e, f = [values[f"{source}/{arm}"] for arm in ("C", "D", "E", "F")]
        for key, delta in {
            "E-C": e - c, "F-C": f - c, "D-E": d - e, "D-F": d - f,
            "E-B": e - values["B"], "interaction": d - e - f + c,
        }.items():
            differences[f"{source}/{key}"] = delta
    for arm in ("E", "F"):
        differences[f"mixed-target/{arm}"] = values[f"mixed/{arm}"] - values[f"target/{arm}"]
    assert set(summary["contrasts"]) == set(differences)
    draws = np.random.default_rng(20261111).integers(len(people), size=(20000, len(people)))
    for key, delta in differences.items():
        reported = summary["contrasts"][key]
        assert set(reported["patient_delta"]) == set(people)
        assert abs(reported["delta"] - delta.mean()) < AP_TOLERANCE
        interval = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(reported["CI95"], interval, atol=AP_TOLERANCE, rtol=0)
        np.testing.assert_allclose(
            [reported["patient_delta"][p] for p in people], delta,
            atol=AP_TOLERANCE, rtol=0,
        )


def main() -> None:
    torch.set_num_threads(4)
    out = study.OUT
    protocol = study.read(out / "protocol.json")
    study.assert_integrity(protocol)
    parent_protocol = study.read(study.PARENT / "protocol.json")
    parent_final = study.read(study.PARENT / "final_status.json")
    assert parent_final["status"] == "verified_validation_pooling_pilot"
    assert study.digest(study.PARENT / "summary.json") == parent_final["summary_hash"]
    assert protocol["folds"] == parent_protocol["folds"]
    assert protocol["C_grid"] == GRID
    assert protocol["feature_dimension"] == 414
    assert protocol["solver"] == dict(
        name="lbfgs", tol=1e-8, max_iter=5000, numerical_threads=1,
        random_state=20261024,
    )
    assert protocol["bootstrap"] == dict(
        seed=20261111, samples=20000, unit="patient", confidence=0.95,
    )
    assert len(protocol["folds"]) == 5
    assert not (out / "RUNNING.lock").exists()
    lock_path = out / "VERIFYING.lock"
    with lock_path.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        protocol_hash = study.digest(out / "protocol.json")
        cache_lock = study.read(study.PARENT / "feature_lock.json")
        assert len(cache_lock) == 10
        cache_hashes = {(study.PARENT / path).resolve(): sha for path, sha in cache_lock.items()}
        assert protocol["feature_hashes"] == {
            str(path.relative_to(study.ROOT)): sha for path, sha in cache_hashes.items()
        }
        historical_readouts = {
            relative: sha for relative, sha in protocol["parent_hashes"].items()
            if Path(relative).name.startswith("readout_") and Path(relative).suffix == ".json"
        }
        expected_historical_paths = {
            str((study.PARENT / f"fold_{fold}" / source / f"readout_{arm}.json").relative_to(study.ROOT))
            for fold in range(5) for source in ("target", "mixed")
            for arm in (("A", "B", "C", "D") if source == "target" else ("C", "D"))
        }
        assert set(historical_readouts) == expected_historical_paths
        cache_count, historical_count, final_count, inner_count, ap_count = 0, 0, 0, 0, 0
        aggregate = defaultdict(list)
        for fold in range(5):
            training, validation, _ = study.parent.base.pool_for(fold)
            roles = protocol["folds"][fold]
            assert {row["patient"] for row in training} == set(roles["train"])
            assert {row["patient"] for row in validation} == set(roles["validation"])
            assert not set(roles["train"]).intersection(roles["validation"] + roles["test"])
            assert not set(roles["validation"]).intersection(roles["test"])
            expected_groups = [sorted(roles["train"])[index::3] for index in range(3)]
            target_physical = None
            for source in ("target", "mixed"):
                parent_folder = study.PARENT / f"fold_{fold}" / source
                cache_path = parent_folder / "features.pt"
                cache_hash = study.digest(cache_path)
                assert cache_hash == cache_hashes[cache_path.resolve()]
                data = torch.load(cache_path, map_location="cpu", weights_only=False)
                verify_cache(data, training + validation, roles)
                if source == "target":
                    target_physical = {key: value["physical"] for key, value in data.items()}
                else:
                    assert target_physical is not None
                    assert all(torch.equal(value["physical"], target_physical[key]) for key, value in data.items())
                cache_count += 1
                for arm in (("A", "B", "C", "D") if source == "target" else ("C", "D")):
                    old_path = parent_folder / f"readout_{arm}.json"
                    expected_hash = historical_readouts[str(old_path.relative_to(study.ROOT))]
                    assert study.digest(old_path) == expected_hash
                    old_record = study.read(old_path)
                    assert (old_record["fold"], old_record["source"], old_record["arm"]) == (fold, source, arm)
                    assert old_record["feature_hash"] == cache_hash
                    assert old_record["protocol_hash"] == parent_final["protocol_hash"]
                    ap_count += verify_saved_events(old_record["events"], validation)
                    key = arm if arm in ("A", "B") else f"{source}/{arm}"
                    aggregate[key].extend(old_record["events"])
                    historical_count += 1
                for arm in ("E", "F"):
                    path = out / f"fold_{fold}" / source / f"readout_{arm}.json"
                    record = study.read(path)
                    assert (record["fold"], record["source"], record["arm"]) == (fold, source, arm)
                    assert record["protocol_hash"] == protocol_hash
                    assert record["feature_hash"] == cache_hash
                    assert record["train_patients"] == sorted(roles["train"])
                    assert record["validation_patients"] == sorted(roles["validation"])
                    candidates = record["selection"]["candidates"]
                    assert [candidate["C"] for candidate in candidates] == GRID
                    for candidate in candidates:
                        collected = []
                        assert [split["heldout_patients"] for split in candidate["splits"]] == expected_groups
                        for split in candidate["splits"]:
                            heldout = set(split["heldout_patients"])
                            assert split["training_patients"] == sorted(set(roles["train"]) - heldout)
                            fitting = [row for row in training if row["patient"] not in heldout]
                            scoring = [row for row in training if row["patient"] in heldout]
                            scaler, model = refit(data, fitting, arm, candidate["C"])
                            assert int(model.n_iter_[0]) == split["iterations"]
                            ap_count += verify_events(data, scoring, arm, scaler, model, split["events"])
                            collected.extend(split["events"])
                            inner_count += 1
                        assert abs(macro(collected) - candidate["patient_macro_AP"]) < AP_TOLERANCE
                    best = max(candidates, key=lambda candidate: candidate["patient_macro_AP"])["C"]
                    assert record["selection"]["C"] == best
                    scaler, model = refit(data, training, arm, best)
                    for actual, saved in (
                        (scaler.mean_, record["scaler_mean"]),
                        (scaler.scale_, record["scaler_scale"]),
                        (model.coef_, record["coefficient"]),
                        (model.intercept_, record["intercept"]),
                    ):
                        np.testing.assert_allclose(actual, saved, atol=REFIT_TOLERANCE, rtol=REFIT_TOLERANCE)
                    assert int(model.n_iter_[0]) == record["iterations"]
                    ap_count += verify_events(data, validation, arm, scaler, model, record["events"])
                    aggregate[f"{source}/{arm}"].extend(record["events"])
                    final_count += 1
                print(f"Verified fold {fold} {source}: cache provenance and two new readouts", flush=True)
        assert len(historical_readouts) == historical_count == 30
        assert cache_count == 10 and final_count == 20 and inner_count == 240
        assert len(list(out.glob("fold_*/*/readout_*.json"))) == 20
        verify_summary(aggregate, protocol_hash)
        study.assert_integrity(protocol)
        timestamp = datetime.now(timezone.utc).isoformat()
        status = "verified_validation_cross_pooling_pilot"
        study.write(out / "final_status.json", dict(
            status=status, time=timestamp, readout_refits=final_count,
            inner_readout_refits=inner_count, independent_AP_reductions=ap_count,
            feature_cache_hash_checks=cache_count,
            historical_readout_hash_checks=historical_count,
            refit_prediction_atol=REFIT_TOLERANCE,
            refit_prediction_rtol=REFIT_TOLERANCE, AP_tolerance=AP_TOLERANCE,
            no_encoder_replays=True, no_historical_refits=True, no_outer_test=True,
            parent_and_historical_hashes_unchanged=True,
            protocol_hash=protocol_hash, summary_hash=study.digest(out / "summary.json"),
        ))
        study.write(out / "status.json", dict(status=status, time=timestamp))
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
