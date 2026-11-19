"""Independent staged verification of matched random and SSL-seed controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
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

import run_onset_random_seed_controls as study


REFIT_TOLERANCE = 1e-9
AP_TOLERANCE = 1e-12
GRID = [0.01, 0.1, 1.0, 10.0]
SEEDS = (17, 29, 43)
NEW_SEEDS = (29, 43)
ARMS = ("C", "E")


def independent_ap(labels: np.ndarray, scores: np.ndarray) -> float:
    """Integrate tied-score precision/recall groups without sklearn AP."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    assert labels.ndim == scores.ndim == 1 and labels.shape == scores.shape
    assert np.isfinite(scores).all() and np.isin(labels, [0, 1]).all()
    assert len(labels) > 0 and labels.sum() > 0
    order = np.argsort(-scores, kind="stable")
    positives, values = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    cumulative = positives.cumsum()[ends]
    increments = np.diff(np.r_[0, cumulative])
    return float(np.sum(increments * cumulative / (ends + 1)) / labels.sum())


def vectors(saved: dict, arm: str) -> np.ndarray:
    """Rebuild the matched 414 columns independently from cached sequences."""
    assert arm in ARMS
    pieces = []
    for field in ("learned", "physical"):
        values = saved[field]
        if field == "physical" and arm == "E":
            pooled = [
                values[:, ids].mean(1) if ids else torch.zeros_like(values[:, 0])
                for ids in saved["support"]["bins"]
            ]
        else:
            pooled = [values[:, 0], values[:, -1], values.mean(1)]
        pieces.extend(value.numpy().astype(np.float64) for value in pooled)
    flags = np.tile(
        [bool(ids) for ids in saved["support"]["bins"]],
        (len(saved["labels"]), 1),
    )
    result = np.concatenate([*pieces, flags], axis=1)
    assert result.shape == (len(saved["labels"]), 414)
    assert np.isfinite(result).all()
    return result


def refit(
    data: dict, rows: list[dict], arm: str, c: float
) -> tuple[StandardScaler, LogisticRegression]:
    """Refit the scaler and logistic model on fitting-patient labels only."""
    x = np.concatenate([vectors(data[row["recording"]], arm) for row in rows])
    y = np.concatenate([data[row["recording"]]["labels"].numpy() for row in rows])
    people = np.concatenate([
        [row["patient"]] * len(data[row["recording"]]["labels"]) for row in rows
    ])
    weights = np.ones(len(y), dtype=np.float64)
    for person in np.unique(people):
        indices = people == person
        weights[indices] = 1.0 / np.count_nonzero(indices)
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
    mean = np.average(x, axis=0, weights=weights)
    variance = np.average((x - mean) ** 2, axis=0, weights=weights)
    np.testing.assert_allclose(scaler.mean_, mean, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(scaler.var_, variance, atol=1e-10, rtol=1e-10)
    return scaler, model


def saved_event_checks(events: list[dict], rows: list[dict]) -> int:
    """Reduce saved logits without refitting an immutable historical model."""
    expected = {row["recording"]: row for row in rows}
    assert len(expected) == len(rows) == len(events)
    assert {event["recording"] for event in events} == set(expected)
    for event in events:
        row = expected[event["recording"]]
        assert event["patient"] == row["patient"]
        assert event["y"] == row["onset_target"]
        value = independent_ap(np.asarray(event["y"]), np.asarray(event["logits"]))
        assert abs(value - event["AP"]) < AP_TOLERANCE
    return len(events)


def event_checks(
    data: dict, rows: list[dict], arm: str, scaler: StandardScaler,
    model: LogisticRegression, events: list[dict],
) -> int:
    count = saved_event_checks(events, rows)
    for event in events:
        scores = model.decision_function(
            scaler.transform(vectors(data[event["recording"]], arm))
        )
        np.testing.assert_allclose(
            scores, event["logits"], atol=REFIT_TOLERANCE, rtol=REFIT_TOLERANCE
        )
        assert abs(independent_ap(np.asarray(event["y"]), scores) - event["AP"]) < AP_TOLERANCE
    return count


def patient_scores(events: list[dict]) -> dict[str, float]:
    grouped = defaultdict(list)
    for event in events:
        grouped[event["patient"]].append(
            independent_ap(np.asarray(event["y"]), np.asarray(event["logits"]))
        )
    return {person: float(np.mean(values)) for person, values in sorted(grouped.items())}


def macro(events: list[dict]) -> float:
    return float(np.mean(list(patient_scores(events).values())))


def verify_cache(data: dict, rows: list[dict], roles: dict) -> None:
    """Check row, channel, label, dtype and sample-aligned temporal provenance."""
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
        expected = dict(
            start=first, stop=last, windows=count, bins=bins,
            window_end_samples=ends.tolist(),
            onset_rounding_seconds=first / 256 - row["onset_seconds"],
        )
        assert saved["support"] == expected and ends[-1] <= last
        for field, width in (("learned", 128), ("physical", 9)):
            value = saved[field]
            assert value.device.type == "cpu" and value.dtype == torch.float32
            assert tuple(value.shape) == (row["channels"], count, width)
            assert torch.isfinite(value).all().item()


@torch.no_grad()
def replay(model: torch.nn.Module, data: dict, rows: list[dict]) -> None:
    """Replay original float32 GPU features directly from immutable raw caches."""
    model.eval().requires_grad_(False)
    for row in rows:
        saved = data[row["recording"]]
        start = math.ceil(row["onset_seconds"] * 256)
        stop = min(start + 2560, math.floor(row["offset_seconds"] * 256))
        wave = np.load(row["raw_cache"], mmap_mode="r")
        x = torch.tensor(wave[:, start:stop].copy(), device="cuda").unfold(1, 256, 128)
        learned = model.contextualize(model.encode(x))[1:].cpu()
        assert learned.dtype == torch.float32 and torch.equal(learned, saved["learned"])
        spectrum = torch.abs(
            torch.fft.rfft(x * torch.hann_window(256, device=x.device), dim=-1)
        ) ** 2 / 256
        parts = [
            torch.log1p(torch.mean(x * x, dim=-1)),
            torch.log1p(torch.mean(torch.abs(x[..., 1:] - x[..., :-1]), dim=-1)),
            torch.asinh(torch.mean(x, dim=-1) / 50),
        ]
        parts += [
            torch.log1p(spectrum[..., lower:upper].sum(-1))
            for lower, upper in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 121))
        ]
        physical = torch.stack(parts, -1).cpu()
        assert physical.dtype == torch.float32 and torch.equal(physical, saved["physical"])


def verify_readout(
    data: dict, training: list[dict], validation: list[dict], roles: dict,
    arm: str, record: dict,
) -> tuple[int, int]:
    """Reproduce every candidate and final fit with independent matrices."""
    assert record["train_patients"] == sorted(roles["train"])
    assert record["validation_patients"] == sorted(roles["validation"])
    expected_groups = [sorted(roles["train"])[index::3] for index in range(3)]
    candidates = record["selection"]["candidates"]
    assert [candidate["C"] for candidate in candidates] == GRID
    ap_count, inner_count = 0, 0
    for candidate in candidates:
        accumulated = []
        assert [split["heldout_patients"] for split in candidate["splits"]] == expected_groups
        for split in candidate["splits"]:
            held = set(split["heldout_patients"])
            assert split["training_patients"] == sorted(set(roles["train"]) - held)
            fitting = [row for row in training if row["patient"] not in held]
            scoring = [row for row in training if row["patient"] in held]
            scaler, model = refit(data, fitting, arm, candidate["C"])
            assert int(model.n_iter_[0]) == split["iterations"]
            ap_count += event_checks(data, scoring, arm, scaler, model, split["events"])
            accumulated.extend(split["events"])
            inner_count += 1
        assert abs(macro(accumulated) - candidate["patient_macro_AP"]) < AP_TOLERANCE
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
    ap_count += event_checks(data, validation, arm, scaler, model, record["events"])
    return ap_count, inner_count


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def state_digest(state: dict) -> str:
    """Hash tensor names, dtypes, shapes and bytes independently of checkpoints."""
    result = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        result.update(name.encode())
        result.update(str(value.dtype).encode())
        result.update(json.dumps(list(value.shape)).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def verify_protocol(protocol: dict) -> None:
    parent = study.read(study.base.OUT / "protocol.json")
    pooling = study.read(study.pool.OUT / "protocol.json")
    assert protocol["scope"] == "validation_only_random_and_seed_controls"
    assert protocol["seeds"] == list(SEEDS) and protocol["new_seeds"] == list(NEW_SEEDS)
    assert protocol["sources"] == ["target", "mixed"] and protocol["arms"] == list(ARMS)
    assert protocol["steps"] == 16000 and protocol["objective"] == "uniform_legacy"
    assert protocol["snapshot_steps"] == [16000]
    assert protocol["checkpoint_interval"] == 250 and protocol["diagnostic_steps"] == [0, 8000, 16000]
    assert protocol["folds"] == parent["folds"] == pooling["folds"]
    assert len(protocol["folds"]) == 5
    assert protocol["inner_groups"] == pooling["inner_groups"]
    assert protocol["optimizer"] == parent["optimizer"] and protocol["config"] == parent["config"]
    assert protocol["source_train_patients"] == parent["source_train_patients"]
    assert protocol["source_reserved"] == parent["source_reserved"]
    assert protocol["endpoint"] == pooling["endpoint"] and protocol["selection"] == pooling["selection"]
    assert protocol["C_grid"] == GRID and protocol["feature_dimension"] == 414
    assert protocol["solver"] == dict(name="lbfgs", tol=1e-8, max_iter=5000,
                                      numerical_threads=1, random_state=20261024)
    assert protocol["bootstrap"] == dict(seed=20261111, samples=20000,
        unit="patient after paired seed averaging", confidence=.95)
    assert protocol["primary"] == "mixed-random/C"
    assert protocol["random_primary"] == "seed_17/mixed-random/C"
    expected = dict(expected_new_trajectories=20, expected_new_trained_features=20,
        expected_random_features=15, expected_new_readouts=70, expected_inner_fits=840,
        expected_historical_readouts=30, random_readouts=30, trained_readouts=40)
    assert all(protocol[key] == value for key, value in expected.items())
    assert all(protocol[key] for key in ("no_outer_test", "no_patient_calibration",
                                         "no_new_onset_encoder_gradients"))


def verify_roles(protocol: dict, fold: int, training: list, validation: list, external: list) -> None:
    roles = protocol["folds"][fold]
    assert {r["patient"] for r in training} == set(roles["train"])
    assert {r["patient"] for r in validation} == set(roles["validation"])
    assert not set(roles["train"]).intersection(roles["validation"] + roles["test"])
    assert not set(roles["validation"]).intersection(roles["test"])
    assert len(external) == 85 and len({r["patient"] for r in external}) == 21
    assert {r["patient"] for r in external} == set(protocol["source_train_patients"])
    assert not {r["patient"] for r in external}.intersection(protocol["source_reserved"])
    assert all(r["source_role"] == "train" for r in external)
    assert not {r["patient"].removeprefix("sub-") for r in external}.intersection(
        roles["train"] + roles["validation"] + roles["test"])


def historical_records(protocol: dict) -> tuple[dict, int]:
    """Read and reduce immutable old logits; never refit or replay old encoders."""
    expected = {}
    for fold in range(5):
        for arm in ("A", "B"):
            expected[study.pool.OUT / f"fold_{fold}/target/readout_{arm}.json"] = (fold, "target", arm)
        for source in ("target", "mixed"):
            expected[study.pool.OUT / f"fold_{fold}/{source}/readout_C.json"] = (fold, source, "C")
            expected[study.cross.OUT / f"fold_{fold}/{source}/readout_E.json"] = (fold, source, "E")
    assert set(protocol["historical_readouts"]) == {str(p.relative_to(study.ROOT)) for p in expected}
    feature_lock = study.read(study.pool.OUT / "feature_lock.json")
    features = {(study.pool.OUT / key).resolve(): value for key, value in feature_lock.items()}
    aggregate, reductions = defaultdict(list), 0
    for path, (fold, source, arm) in expected.items():
        assert study.digest(path) == protocol["historical_readouts"][str(path.relative_to(study.ROOT))]
        record = study.read(path)
        assert (record["fold"], record["source"], record["arm"]) == (fold, source, arm)
        parent = study.cross.OUT if arm == "E" else study.pool.OUT
        assert record["protocol_hash"] == study.digest(parent / "protocol.json")
        assert record["feature_hash"] == features[(study.pool.OUT / f"fold_{fold}/{source}/features.pt").resolve()]
        _, validation, _ = study.base.pool_for(fold)
        reductions += saved_event_checks(record["events"], validation)
        key = arm if arm in ("A", "B") else f"seed_17/{source}/{arm}"
        aggregate[key].extend(record["events"])
    return aggregate, reductions


def verify_summary(aggregate: dict, protocol: dict, stage: str) -> None:
    """Reduce AP, paired seed means and patient bootstrap independently."""
    path = study.OUT / ("random_summary.json" if stage == "random" else "summary.json")
    summary = study.read(path)
    assert summary["stage"] == ("random" if stage == "random" else "full")
    assert summary["protocol_hash"] == study.digest(study.OUT / "protocol.json")
    assert summary["primary"] == protocol["random_primary" if stage == "random" else "primary"]
    assert summary["limitations"] == protocol["limitations"]
    assert set(summary["results"]) == set(aggregate)
    scores = {key: patient_scores(events) for key, events in aggregate.items()}
    people = sorted(scores["A"])
    assert len(people) == 12 and all(sorted(values) == people for values in scores.values())
    arrays = {key: np.array([values[p] for p in people]) for key, values in scores.items()}
    for key, events in aggregate.items():
        assert len(events) == 26 and len({e["recording"] for e in events}) == 23
        reported = summary["results"][key]
        assert reported["event_fold_instances"] == 26
        assert set(reported["patient_AP"]) == set(people)
        assert abs(reported["patient_macro_AP"] - arrays[key].mean()) < AP_TOLERANCE
        np.testing.assert_allclose([reported["patient_AP"][p] for p in people], arrays[key],
                                   atol=AP_TOLERANCE, rtol=0)
    differences, seed_differences = {}, {}
    if stage == "random":
        assert not summary["seed_means"]
        for source in ("target", "mixed"):
            for arm in ARMS:
                differences[f"seed_17/{source}-random/{arm}"] = (
                    arrays[f"seed_17/{source}/{arm}"] - arrays[f"seed_17/random/{arm}"])
        for seed in SEEDS:
            for arm in ARMS:
                differences[f"seed_{seed}/random-physical/{arm}"] = (
                    arrays[f"seed_{seed}/random/{arm}"] - arrays["A" if arm == "C" else "B"])
    else:
        means = {}
        expected = {f"{source}/{arm}" for source in ("target", "mixed", "random") for arm in ARMS}
        assert set(summary["seed_means"]) == expected
        for key in expected:
            values = np.stack([arrays[f"seed_{seed}/{key}"] for seed in SEEDS])
            means[key] = values.mean(0)
            reported = summary["seed_means"][key]
            assert set(reported["patient_AP"]) == set(people)
            assert set(reported["seed_AP"]) == {str(seed) for seed in SEEDS}
            np.testing.assert_allclose([reported["patient_AP"][p] for p in people], means[key],
                                       atol=AP_TOLERANCE, rtol=0)
            np.testing.assert_allclose([reported["seed_AP"][str(seed)] for seed in SEEDS], values.mean(1),
                                       atol=AP_TOLERANCE, rtol=0)
            assert abs(reported["patient_macro_AP"] - means[key].mean()) < AP_TOLERANCE
            assert abs(reported["seed_SD"] - values.mean(1).std(ddof=1)) < AP_TOLERANCE
        for source in ("target", "mixed"):
            for arm in ARMS:
                differences[f"{source}-random/{arm}"] = means[f"{source}/{arm}"] - means[f"random/{arm}"]
                seed_differences[f"{source}-random/{arm}"] = np.stack([
                    arrays[f"seed_{seed}/{source}/{arm}"] - arrays[f"seed_{seed}/random/{arm}"]
                    for seed in SEEDS])
        for arm in ARMS:
            differences[f"mixed-target/{arm}"] = means[f"mixed/{arm}"] - means[f"target/{arm}"]
            seed_differences[f"mixed-target/{arm}"] = np.stack([
                arrays[f"seed_{seed}/mixed/{arm}"] - arrays[f"seed_{seed}/target/{arm}"] for seed in SEEDS])
        for source in ("target", "mixed", "random"):
            differences[f"{source}/E-C"] = means[f"{source}/E"] - means[f"{source}/C"]
            seed_differences[f"{source}/E-C"] = np.stack([
                arrays[f"seed_{seed}/{source}/E"] - arrays[f"seed_{seed}/{source}/C"] for seed in SEEDS])
            for arm in ARMS:
                differences[f"{source}-physical/{arm}"] = means[f"{source}/{arm}"] - arrays["A" if arm == "C" else "B"]
                seed_differences[f"{source}-physical/{arm}"] = np.stack([
                    arrays[f"seed_{seed}/{source}/{arm}"] - arrays["A" if arm == "C" else "B"]
                    for seed in SEEDS])
    assert set(summary["contrasts"]) == set(differences)
    draws = np.random.default_rng(20261111).integers(len(people), size=(20000, len(people)))
    for key, delta in differences.items():
        reported = summary["contrasts"][key]
        assert set(reported["patient_delta"]) == set(people)
        assert abs(reported["delta"] - delta.mean()) < AP_TOLERANCE
        np.testing.assert_allclose(reported["CI95"], np.percentile(delta[draws].mean(1), [2.5, 97.5]),
                                   atol=AP_TOLERANCE, rtol=0)
        np.testing.assert_allclose([reported["patient_delta"][p] for p in people], delta,
                                   atol=AP_TOLERANCE, rtol=0)
        if stage == "final":
            assert set(reported["seed_delta"]) == {str(seed) for seed in SEEDS}
            values = seed_differences[key]
            np.testing.assert_allclose(values.mean(0), delta, atol=AP_TOLERANCE, rtol=0)
            np.testing.assert_allclose([reported["seed_delta"][str(seed)] for seed in SEEDS],
                                       values.mean(1), atol=AP_TOLERANCE, rtol=0)
            assert abs(reported["seed_SD"] - values.mean(1).std(ddof=1)) < AP_TOLERANCE


def independent_plan(rows: list, ordinal: int, rng: np.random.Generator) -> dict:
    """Replay the fixed uniform sampler without using runner sampling helpers."""
    patients = sorted({row["patient"] for row in rows})
    person = patients[(ordinal // 2) % len(patients)]
    eligible = [row for row in rows if row["patient"] == person]
    row = eligible[int(rng.integers(len(eligible)))]
    count = int(rng.choice([size for size in (8, 16, 32, 64) if size <= row["channels"]]))
    channels = rng.choice(row["channels"], count, replace=False)
    last = row["samples"] // 256 - 4
    anchor = int(rng.integers(2, last - 4))
    distant = np.arange(2, last + 1)
    distant = distant[np.abs(distant - anchor) >= 20]
    adjacent = bool(ordinal % 2)
    companion = anchor + 4 if adjacent else int(rng.choice(distant))
    donor = int(rng.choice(distant))
    replaced = np.zeros(count, dtype=bool)
    replaced[rng.choice(count, max(1, round(.2 * count)), replace=False)] = True
    starts = [anchor, companion, donor]
    phases = []
    for start in starts:
        if start + 4 <= row["onset_seconds"]:
            phases.append("background")
        elif start >= row["onset_seconds"] and start + 4 <= min(row["onset_seconds"] + 10, row["offset_seconds"]):
            phases.append("onset")
        elif start >= row["onset_seconds"] + 10 and start + 4 <= row["offset_seconds"]:
            phases.append("later")
        else:
            phases.append("boundary_or_postictal")
    return dict(patient=person, recording=row["recording"], channels=channels.tolist(),
                starts=starts, adjacent=adjacent, replaced=replaced.tolist(),
                requested_phase="uniform", phases=phases)


def sampling_receipts(seed: int, fold: int, training: list, external: list) -> dict:
    """Rebuild all new source plans and sparse coverage without loading signals."""
    digests, coverage = {}, {}
    for source, rows, updates, rng_seed in (
        ("target", training, 16000, seed + fold * 1000),
        ("external", external, 8000, 200000 + seed + fold * 1000),
    ):
        rng, checksum = np.random.default_rng(rng_seed), hashlib.sha256()
        saved = {}
        for index in range(updates * 2):
            plan = independent_plan(rows, index, rng)
            if index // 2 < 8000:
                checksum.update(json.dumps(plan, sort_keys=True).encode())
            if (index // 2) % 250 == 0:
                saved[index] = plan
        digests[source] = checksum.hexdigest()
        coverage[source] = saved
    result = {}
    for source in ("target", "mixed"):
        expected = []
        for key in ("target", "external"):
            for index, plan in coverage[key].items():
                ordinal, micro = divmod(index, 2)
                if (source == "target" and key == "external") or (source == "mixed" and ordinal >= 8000):
                    continue
                step = ordinal + 1 if source == "target" else ordinal * 2 + (1 if key == "target" else 2)
                expected.append(dict(step=step, source=key, source_update=ordinal + 1, microbatch=micro, **plan))
        result[source] = dict(
            coverage=sorted(expected, key=lambda entry: (entry["step"], entry["microbatch"])),
            plan_digests=dict(target_first8000=digests["target"], external=(
                digests["external"] if source == "mixed" else hashlib.sha256().hexdigest())),
        )
    return result


def verify_trajectory(seed: int, fold: int, source: str, training: list, validation: list,
                      external: list, expected_sampling: dict, initial: dict) -> dict:
    path = study.folder(seed, fold, source)
    complete = study.read(path / "complete.json")
    assert (complete["seed"], complete["fold"], complete["source"], complete["objective"]) == (
        seed, fold, source, "uniform_legacy")
    assert complete["protocol_hash"] == study.digest(study.OUT / "protocol.json")
    assert complete["initial_state_hash"] == state_digest(initial)
    counts = {"target": 16000, "external": 0} if source == "target" else {"target": 8000, "external": 8000}
    assert complete["counts"] == counts
    assert complete["snapshots"] == {"step_16000.pt": study.digest(path / "step_16000.pt")}
    assert complete["training_patients"] == sorted({r["patient"] for r in training})
    assert complete["external_patients"] == (sorted({r["patient"] for r in external}) if source == "mixed" else [])
    assert complete["clinical_contact_labels_used"] is False
    assert complete["coverage"] == expected_sampling["coverage"]
    assert complete["plan_digests"] == expected_sampling["plan_digests"]
    history = study.read(path / "history.json")
    assert [item["step"] for item in history] == list(range(250, 16001, 250))
    keys = ("target",) if source == "target" else ("target", "external")
    curve = {}
    for entry in history:
        assert all(np.isfinite(value) for value in entry.values())
        lr = 1e-4 * (.1 + .9 * .5 * (1 + math.cos(math.pi * (entry["step"] - 1) / 16000)))
        assert abs(lr - entry["lr"]) < 1e-15
        assert all(f"{key}/loss" in entry for key in keys)
    for key in keys:
        values = np.array([entry[f"{key}/loss"] for entry in history])
        slope = float(np.polyfit(np.arange(8), values[-8:], 1)[0] / 250)
        curve[key] = dict(previous_eight_mean=float(values[-16:-8].mean()),
                          final_eight_mean=float(values[-8:].mean()), final_per_update_slope=slope,
                          declining_at_cap=bool(slope < 0), convergence_not_established=True)
    heldout = []
    plans = []
    rng = np.random.default_rng(310000 + fold)
    for index in range(64):
        plans.append(independent_plan(validation, index, rng))
    for step in (0, 8000, 16000):
        diagnostics = study.read(path / f"heldout_{step}.json")
        trials = diagnostics["trials"]
        assert len(trials) == 64
        assert [trial["index"] for trial in trials] == list(range(64))
        assert [trial["plan"] for trial in trials] == plans
        assert abs(diagnostics["mean_loss"] - np.mean([trial["loss"] for trial in trials])) < AP_TOLERANCE
        for trial in trials:
            assert all(np.isfinite(value) for key, value in trial.items() if key != "plan")
        fields = ("loss", "continuity_loss", "replacement_loss", "replacement_AUROC")
        heldout.append(dict(step=step, **{key: float(np.mean([trial[key] for trial in trials])) for key in fields}))
    return dict(seed=seed, fold=fold, source=source, counts=counts,
                source_sampling_verified=True, learning_curve=curve, heldout_pretext=heldout)


def verify_new_features(seed: int, fold: int, source: str, protocol: dict,
                        training: list, validation: list) -> tuple[dict, dict]:
    location = study.folder(seed, fold, source)
    receipt = study.read(location / "feature_receipt.json")
    assert (receipt["seed"], receipt["fold"], receipt["source"]) == (seed, fold, source)
    assert receipt["protocol_hash"] == study.digest(study.OUT / "protocol.json")
    assert receipt["encoder_float32"] is True
    assert receipt["feature_hash"] == study.digest(location / "features.pt")
    model = study.base.make_model(seed)
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_hash = state_digest(initial)
    frozen = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
    assert receipt["initial_state_hash"] == initial_hash
    checkpoint_path = location / ("initial.pt" if source == "random" else "step_16000.pt")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert receipt["checkpoint_hash"] == study.digest(checkpoint_path)
    assert (saved["seed"], saved["fold"], saved["source"]) == (seed, fold, source)
    assert saved["protocol_hash"] == receipt["protocol_hash"] and saved["initial_state_hash"] == initial_hash
    assert set(saved["state"]) == set(initial)
    assert all(value.dtype == torch.float32 for value in saved["state"].values() if value.is_floating_point())
    if source == "random":
        assert receipt["encoder_hash"] == initial_hash == state_digest(saved["state"])
        assert all(torch.equal(initial[key], value) for key, value in saved["state"].items())
    else:
        assert receipt["encoder_hash"] == study.digest(checkpoint_path)
        assert saved["step"] == 16000 and saved["objective"] == "uniform_legacy"
        assert saved["counts"] == ({"target": 16000, "external": 0} if source == "target" else {"target": 8000, "external": 8000})
        assert frozen and all(torch.equal(saved["state"][name], initial[name]) for name in frozen)
        assert any(not torch.equal(saved["state"][name], value) for name, value in initial.items())
        model.load_state_dict(saved["state"])
    data = torch.load(location / "features.pt", map_location="cpu", weights_only=False)
    verify_cache(data, training + validation, protocol["folds"][fold])
    replay(model, data, training + validation)
    del model, saved
    torch.cuda.empty_cache()
    return data, initial


def expected_random_artifacts() -> set[Path]:
    paths = {study.folder(seed, fold, "random") / name for seed in SEEDS for fold in range(5)
             for name in ("initial.pt", "features.pt", "feature_receipt.json", "readout_C.json", "readout_E.json")}
    paths.update(study.OUT / name for name in ("random_summary.json", "random_feature_lock.json",
                 "random_representation_lock.json", "random_verification_details.json",
                 "execution_environment.json"))
    return paths


def validate_random_receipt() -> dict:
    """Reuse the completed random verification without repeating any GPU/fit work."""
    receipt = study.read(study.OUT / "random_final_status.json")
    assert receipt["status"] == "verified_validation_random_control_stage"
    assert receipt["protocol_hash"] == study.digest(study.OUT / "protocol.json")
    assert receipt["summary_hash"] == study.digest(study.OUT / "random_summary.json")
    assert receipt["float32_random_encoder_replays"] == 15
    assert receipt["readout_refits"] == 30 and receipt["inner_readout_refits"] == 360
    assert set(receipt["artifact_hashes"]) == {str(p.relative_to(study.OUT)) for p in expected_random_artifacts()}
    for relative, checksum in receipt["artifact_hashes"].items():
        assert study.digest(study.OUT / relative) == checksum, relative
    return receipt


def verify_locks(stage: str) -> None:
    random_paths = {study.folder(seed, fold, "random") / "initial.pt" for seed in SEEDS for fold in range(5)}
    random_features = {path.with_name("features.pt") for path in random_paths}
    expected_random = {str(path.relative_to(study.ROOT)): study.digest(path) for path in random_paths}
    assert study.read(study.OUT / "random_representation_lock.json") == expected_random
    assert study.read(study.OUT / "random_feature_lock.json") == {
        str(path.relative_to(study.OUT)): study.digest(path) for path in random_features}
    if stage == "final":
        representations = dict(expected_random)
        features = set(random_features)
        for seed in SEEDS:
            for fold in range(5):
                for source in ("target", "mixed"):
                    location = (study.base.OUT / f"fold_{fold}/uniform_legacy/{source}" if seed == 17
                                else study.folder(seed, fold, source))
                    path = location / "step_16000.pt"
                    representations[str(path.relative_to(study.ROOT))] = study.digest(path)
                    if seed != 17:
                        features.add(location / "features.pt")
        assert len(representations) == 45 and len(features) == 35
        assert study.read(study.OUT / "representation_lock.json") == representations
        assert study.read(study.OUT / "feature_lock.json") == {
            str(path.relative_to(study.OUT)): study.digest(path) for path in features}


def main(stage: str) -> None:
    study.base.configure()
    protocol = study.checked()
    verify_protocol(protocol)
    assert not (study.OUT / "RUNNING.lock").exists()
    # A completed receipt is immutable; repeated launcher calls only check bytes.
    if stage == "random" and (study.OUT / "random_final_status.json").exists():
        validate_random_receipt()
        print("Reused the immutable verified random stage", flush=True)
        return
    if stage == "final" and (study.OUT / "final_status.json").exists():
        final = study.read(study.OUT / "final_status.json")
        assert final["status"] == "verified_validation_random_seed_pilot"
        assert final["protocol_hash"] == study.digest(study.OUT / "protocol.json")
        for relative, checksum in final["artifact_hashes"].items():
            assert study.digest(study.OUT / relative) == checksum
        validate_random_receipt()
        print("Reused the immutable verified final stage", flush=True)
        return
    lock_path = study.OUT / "VERIFYING.lock"
    with lock_path.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        prior = validate_random_receipt() if stage == "final" else None
        verify_locks(stage)
        aggregate, ap_count = historical_records(protocol)
        replay_count, final_count, inner_count = 0, 0, 0
        replays, trajectories = [], []
        for seed in SEEDS if stage == "random" else NEW_SEEDS:
            for fold in range(5):
                training, validation, external = study.base.pool_for(fold)
                verify_roles(protocol, fold, training, validation, external)
                expected_sampling = (sampling_receipts(seed, fold, training, external)
                                     if stage == "final" else None)
                for source in ("random",) if stage == "random" else ("target", "mixed"):
                    location = study.folder(seed, fold, source)
                    data, initial = verify_new_features(seed, fold, source, protocol, training, validation)
                    if stage == "final":
                        trajectories.append(verify_trajectory(seed, fold, source, training, validation,
                            external, expected_sampling[source], initial))
                    replay_count += 1
                    replays.append(dict(seed=seed, fold=fold, source=source,
                        feature_hash=study.digest(location / "features.pt"), maximum_float32_error=0.))
                    for arm in ARMS:
                        record = study.read(location / f"readout_{arm}.json")
                        assert (record["seed"], record["fold"], record["source"], record["arm"]) == (seed, fold, source, arm)
                        assert record["protocol_hash"] == study.digest(study.OUT / "protocol.json")
                        assert record["feature_hash"] == study.digest(location / "features.pt")
                        count, inner = verify_readout(data, training, validation, protocol["folds"][fold], arm, record)
                        ap_count += count
                        inner_count += inner
                        final_count += 1
                        aggregate[f"seed_{seed}/{source}/{arm}"].extend(record["events"])
                    del data, initial
                    print(f"Verified {stage} features {replay_count}: seed {seed}, fold {fold}, {source}", flush=True)
        if stage == "final":
            for seed in SEEDS:
                for fold in range(5):
                    _, validation, _ = study.base.pool_for(fold)
                    for arm in ARMS:
                        record = study.read(study.folder(seed, fold, "random") / f"readout_{arm}.json")
                        ap_count += saved_event_checks(record["events"], validation)
                        aggregate[f"seed_{seed}/random/{arm}"].extend(record["events"])
            assert (replay_count, final_count, inner_count, len(trajectories)) == (20, 40, 480, 20)
        else:
            assert (replay_count, final_count, inner_count) == (15, 30, 360)
        expected_readouts = 30 if stage == "random" else 70
        assert len(list(study.OUT.glob("seed_*/fold_*/*/readout_*.json"))) == expected_readouts
        verify_summary(aggregate, protocol, stage)
        verify_locks(stage)
        study.assert_integrity(protocol)
        details_name = "random_verification_details.json" if stage == "random" else "verification_details.json"
        study.write(study.OUT / details_name, dict(replays=replays, trajectories=trajectories,
            stage_AP_reductions=ap_count, historical_readouts_reduced=30,
            interpretation="Pretext diagnostics are descriptive; declining loss at the cap leaves budget unresolved."))
        status = ("verified_validation_random_control_stage" if stage == "random"
                  else "verified_validation_random_seed_pilot")
        summary_path = study.OUT / ("random_summary.json" if stage == "random" else "summary.json")
        if stage == "random":
            artifact_paths = expected_random_artifacts()
        else:
            artifact_paths = expected_random_artifacts() | {
                study.OUT / name for name in ("random_final_status.json", "representation_lock.json",
                    "feature_lock.json", "summary.json", "verification_details.json")}
            artifact_paths.update(study.folder(seed, fold, source) / name for seed in NEW_SEEDS
                for fold in range(5) for source in ("target", "mixed") for name in (
                    "step_16000.pt", "complete.json", "history.json", "heldout_0.json",
                    "heldout_8000.json", "heldout_16000.json", "features.pt", "feature_receipt.json",
                    "readout_C.json", "readout_E.json"))
        receipt = dict(status=status, time=timestamp(),
            protocol_hash=study.digest(study.OUT / "protocol.json"), summary_hash=study.digest(summary_path),
            artifact_hashes={str(path.relative_to(study.OUT)): study.digest(path) for path in sorted(artifact_paths)},
            float32_random_encoder_replays=15, float32_trained_encoder_replays=0 if stage == "random" else 20,
            float32_encoder_replays=15 if stage == "random" else 35,
            readout_refits=30 if stage == "random" else 70,
            inner_readout_refits=360 if stage == "random" else 840,
            stage_readout_refits=final_count, stage_inner_readout_refits=inner_count,
            stage_encoder_replays=replay_count, stage_independent_AP_reductions=ap_count,
            independent_AP_reductions=ap_count + (prior["independent_AP_reductions"] if prior else 0),
            historical_readout_hash_checks=30, historical_refits=0, historical_encoder_replays=0,
            random_stage_replayed=False, source_and_patient_provenance=True,
            matched_source_sampling=stage == "final", historical_hashes_unchanged=True,
            refit_prediction_atol=REFIT_TOLERANCE, refit_prediction_rtol=REFIT_TOLERANCE,
            AP_tolerance=AP_TOLERANCE, seeds=list(SEEDS), no_outer_test=True)
        if prior:
            receipt["random_final_status_hash"] = study.digest(study.OUT / "random_final_status.json")
        study.write(study.OUT / ("random_final_status.json" if stage == "random" else "final_status.json"), receipt)
        study.write(study.OUT / "status.json", dict(status=status, time=timestamp()))
        print(f"Completed {status}", flush=True)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("random", "final"), required=True)
    main(parser.parse_args().stage)
