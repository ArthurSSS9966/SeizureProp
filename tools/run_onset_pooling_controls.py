"""Locked development-only pooling factorial; never optimizes an SSL encoder."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

import run_external_ssl_source_controls as base

ROOT = base.ROOT
OUT = ROOT / "result/external_onset_pooling_20261109"
SOURCES = ("target", "mixed")
GRID = (0.01, 0.1, 1.0, 10.0)
read, write, digest = base.read, base.write, base.digest


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def supports(row: dict) -> dict:
    start = math.ceil(row["onset_seconds"] * 256)
    stop = min(math.floor(row["offset_seconds"] * 256), start + 2560)
    count = (stop - start - 256) // 128 + 1
    assert count >= 1 and stop <= row["samples"]
    ends = 1 + np.arange(count) * 0.5
    bins = [np.flatnonzero((ends > lo) & (ends <= hi)).tolist()
            for lo, hi in ((0, 1), (1, 3), (3, 10))]
    return dict(start=start, stop=stop, windows=count, bins=bins,
                window_end_samples=(start + 256 + np.arange(count) * 128).tolist(),
                onset_rounding_seconds=start / 256 - row["onset_seconds"])


def physical_sequence(x: torch.Tensor) -> torch.Tensor:
    power = torch.fft.rfft(x.float() * torch.hann_window(256, device=x.device), dim=-1).abs().square() / 256
    values = [torch.log1p(x.square().mean(-1)), torch.log1p(x.diff().abs().mean(-1)),
              torch.asinh(x.mean(-1) / 50)]
    values += [torch.log1p(power[..., lo:hi].sum(-1))
               for lo, hi in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 121))]
    return torch.stack(values, -1)


def pool(sequence: torch.Tensor, bins: list[list[int]], method: str) -> torch.Tensor:
    if method == "global":
        vectors = [sequence[:, 0], sequence[:, -1], sequence.mean(1)]
    elif method == "bins":
        vectors = [sequence[:, ids].mean(1) if ids else torch.zeros_like(sequence[:, 0]) for ids in bins]
    else:
        raise ValueError(method)
    return torch.cat(vectors, -1)


def vector(saved: dict, arm: str) -> np.ndarray:
    method = "global" if arm in ("A", "C") else "bins"
    bins = saved["support"]["bins"]
    parts = []
    if arm in ("C", "D"):
        parts.append(pool(saved["learned"], bins, method))
    parts.append(pool(saved["physical"], bins, method))
    # Same three availability flags in every arm, even when all are one.
    parts.append(torch.tensor([bool(ids) for ids in bins], dtype=torch.float32).expand(len(saved["labels"]), -1))
    return torch.cat(parts, -1).numpy().astype(np.float64)


def matrix(data: dict, rows: list[dict], arm: str) -> tuple:
    arrays, labels, people = [], [], []
    for row in rows:
        saved = data[row["recording"]]
        arrays.append(vector(saved, arm))
        labels.extend(saved["labels"].tolist())
        people.extend([row["patient"]] * len(saved["labels"]))
    return np.concatenate(arrays), np.asarray(labels), np.asarray(people)


def fit(x: np.ndarray, y: np.ndarray, people: np.ndarray, c: float) -> tuple:
    weights = np.array([1 / np.sum(people == p) for p in people])
    weights *= len(weights) / weights.sum()
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, tol=1e-8, random_state=20261024)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        scaler = StandardScaler().fit(x, sample_weight=weights)
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(scaler.transform(x), y, sample_weight=weights)
    assert int(clf.n_iter_[0]) < 5000
    return scaler, clf


def events(data: dict, rows: list[dict], arm: str, scaler: StandardScaler, clf: LogisticRegression) -> list[dict]:
    result = []
    for row in rows:
        saved = data[row["recording"]]
        logits = clf.decision_function(scaler.transform(vector(saved, arm)))
        y = saved["labels"].numpy()
        result.append(dict(patient=row["patient"], recording=row["recording"],
                           y=y.tolist(), logits=logits.tolist(),
                           AP=float(average_precision_score(y, logits))))
    return result


def patient_scores(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient"]].append(row["AP"])
    return {p: float(np.mean(values)) for p, values in sorted(groups.items())}


def inner_groups(training: list[dict]) -> list[list[str]]:
    patients = sorted({r["patient"] for r in training})
    return [patients[i::3] for i in range(3)]


def select(data: dict, training: list[dict], arm: str) -> dict:
    history = []
    for c in GRID:
        all_events, splits = [], []
        for group in inner_groups(training):
            fit_rows = [r for r in training if r["patient"] not in group]
            held_rows = [r for r in training if r["patient"] in group]
            scaler, clf = fit(*matrix(data, fit_rows, arm), c)
            result = events(data, held_rows, arm, scaler, clf)
            all_events.extend(result)
            splits.append(dict(training_patients=sorted({r["patient"] for r in fit_rows}),
                               heldout_patients=group, events=result))
        history.append(dict(C=c, patient_macro_AP=float(np.mean(list(patient_scores(all_events).values()))), splits=splits))
    # Ascending grid, exact ties favor stronger regularization.
    best = max(history, key=lambda item: item["patient_macro_AP"])
    return dict(C=best["C"], candidates=history)


def assert_hashes(protocol: dict) -> None:
    repair = read(OUT / "implementation_repair.json")
    assert digest(OUT / "protocol.json") == repair["protocol_sha256"]
    for name, record in repair["code_repairs"].items():
        assert protocol["code"][name] == record["original_sha256"]
        assert digest(OUT / record["original_preserved"]) == record["original_sha256"]
    for section in ("protected", "code", "checkpoints", "raw_caches"):
        for name, expected in protocol[section].items():
            if section == "code" and name in repair["code_repairs"]:
                expected = repair["code_repairs"][name]["corrected_sha256"]
            assert digest(ROOT / name) == expected, (section, name)


def lock() -> None:
    assert not (OUT / "protocol.json").exists(), "Protocol already locked"
    assert read(base.OUT / "final_status.json")["status"] == "verified_validation_mechanism_pilot"
    assert digest(base.OUT / "summary.json") == read(base.OUT / "final_status.json")["summary_hash"]
    source = read(base.OUT / "representation_lock.json")
    checkpoints = {}
    for fold in range(5):
        for origin in SOURCES:
            relative = str(Path(f"fold_{fold}/uniform_legacy/{origin}/step_16000.pt"))
            path = base.OUT / relative
            assert digest(path) == source["snapshots"][relative]
            checkpoints[str(path.relative_to(ROOT))] = digest(path)
    protected = {}
    for folder in (base.PARENT, base.OUT, ROOT / "result/external_onset_dynamics_ssl_20261025",
                   ROOT / "result/external_onset_architecture_20261101"):
        for name in ("protocol.json", "training_protocol.json", "data_manifest.json", "summary.json",
                     "final_status.json", "representation_lock.json", "implementation_repair.json", "execution_provenance.json"):
            path = folder / name
            if path.exists():
                protected[str(path.relative_to(ROOT))] = digest(path)
    code_paths = {Path(__file__).resolve(), ROOT / "tools/verify_onset_pooling_controls.py",
                  ROOT / "docs/external_onset_pooling_20261109.md"}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if Path(filename).is_absolute() and path.is_file() and path.is_relative_to(ROOT) and path.suffix == ".py":
                code_paths.add(path)
    rows = base.manifest()["target"]
    caches = {str(Path(r["raw_cache"]).relative_to(ROOT)): digest(Path(r["raw_cache"])) for r in rows}
    p = dict(scope="validation_only_temporal_pooling_factorial", created_at=now(), seed=17,
             folds=read(base.PARENT / "training_protocol.json")["folds"],
             arms={"A":"physical_global", "B":"physical_bins", "C":"learned_plus_physical_global", "D":"learned_plus_physical_bins"},
             sources=list(SOURCES), C_grid=list(GRID), inner_folds=3,
             inner_groups={str(f):inner_groups(base.pool_for(f)[0]) for f in range(5)},
             bin_intervals="(0,1],(1,3],(3,10] seconds from sample-aligned onset; window END assignment",
             padding="zero vector for absent bins; same three presence flags in A/B/C/D",
             endpoint="all-channel up-to10s per-event AP, event-fold instances averaged within patient then patients equally",
             inner_limitation="Frozen encoder saw inner holdout patient waveforms during original SSL, but no inner holdout labels enter scaler/readout fitting. Outer validation patients absent from fold encoder training.",
             selection="Three sorted-patient round-robin inner folds; maximize pooled inner patient-macro AP; exact ties choose lowest C. Never select on outer development results.",
             practical_threshold=0.02, bootstrap=dict(seed=20261109, samples=20000, unit="patient", confidence=0.95),
             expected_features=10, expected_readouts=30, no_outer_test=True, no_new_ssl=True,
             protected=protected, code={str(x.relative_to(ROOT)):digest(x) for x in sorted(code_paths)},
             checkpoints=checkpoints, raw_caches=caches,
             support={r["recording"]:supports(r) for r in rows})
    write(OUT / "protocol.json", p)
    write(OUT / "status.json", dict(status="locked", time=now(), protocol_hash=digest(OUT / "protocol.json")))
    print("Locked 10 frozen encoders and 30 new readouts; no new SSL optimization", flush=True)


@torch.no_grad()
def extract(model: torch.nn.Module, rows: list[dict]) -> dict:
    result = {}
    for row in rows:
        x, baseline = base.old.onset_inputs(row, "zero")
        assert baseline is None and x.dtype == torch.float32
        physical = physical_sequence(x)
        learned = model.contextualize(model.encode(x))[1:]
        support = supports(row)
        assert learned.shape[1] == physical.shape[1] == support["windows"]
        assert torch.equal(pool(physical, support["bins"], "global"), base.physical_features(x))
        result[row["recording"]] = dict(patient=row["patient"], names=row["names"],
             labels=torch.tensor(row["onset_target"]), support=support,
             physical=physical.cpu(), learned=learned.cpu())
    return result


def run() -> None:
    base.configure()
    p = read(OUT / "protocol.json")
    assert_hashes(p)
    with (OUT / "RUNNING.lock").open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        for fold in range(5):
            train, validation, _ = base.pool_for(fold)
            for source in SOURCES:
                folder = OUT / f"fold_{fold}" / source
                path = folder / "features.pt"
                receipt = folder / "feature_receipt.json"
                if receipt.exists():
                    assert digest(path) == read(receipt)["sha256"]
                    continue
                model = base.make_model().eval().requires_grad_(False)
                origin = base.OUT / f"fold_{fold}/uniform_legacy/{source}/step_16000.pt"
                model.load_state_dict(torch.load(origin, weights_only=False, map_location=base.DEVICE)["state"])
                data = extract(model, train + validation)
                base.checkpoint(path, data)
                write(receipt, dict(sha256=digest(path), checkpoint=digest(origin), protocol=digest(OUT / "protocol.json")))
                write(OUT / "status.json", dict(status="extracting", fold=fold, source=source, time=now()))
                print(f"Features fold{fold} {source}: {len(data)} events", flush=True)
                del model, data
                gc.collect()
                torch.cuda.empty_cache()
        paths = sorted(OUT.glob("fold_*/*/features.pt"))
        assert len(paths) == 10
        write(OUT / "feature_lock.json", {str(path.relative_to(OUT)):digest(path) for path in paths})
        for fold in range(5):
            train, validation, _ = base.pool_for(fold)
            for source in SOURCES:
                folder = OUT / f"fold_{fold}" / source
                data = torch.load(folder / "features.pt", weights_only=False, map_location="cpu")
                for arm in (("A", "B", "C", "D") if source == "target" else ("C", "D")):
                    path = folder / f"readout_{arm}.json"
                    if path.exists():
                        old = read(path)
                        assert old["protocol_hash"] == digest(OUT / "protocol.json")
                        assert old["feature_hash"] == digest(folder / "features.pt")
                        continue
                    selection = select(data, train, arm)
                    scaler, clf = fit(*matrix(data, train, arm), selection["C"])
                    result = dict(fold=fold, source=source, arm=arm, selection=selection,
                         numerical_repair_hash=digest(OUT / "implementation_repair.json"),
                         train_patients=sorted({r["patient"] for r in train}),
                         validation_patients=sorted({r["patient"] for r in validation}),
                         scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                         coefficient=clf.coef_.tolist(), intercept=clf.intercept_.tolist(),
                         iterations=int(clf.n_iter_[0]), events=events(data, validation, arm, scaler, clf),
                         protocol_hash=digest(OUT / "protocol.json"), feature_hash=digest(folder / "features.pt"))
                    write(path, result)
                    count = len(list(OUT.glob("fold_*/*/readout_*.json")))
                    write(OUT / "status.json", dict(status="readouts", completed=count, total=30, time=now()))
                    print(f"Readout {count}/30: fold{fold} {source} {arm}, C={selection['C']}", flush=True)
        summarize()
        assert_hashes(p)
        write(OUT / "status.json", dict(status="awaiting_independent_verification", readouts=30, time=now()))
    finally:
        (OUT / "RUNNING.lock").unlink()


def summarize() -> None:
    groups = defaultdict(list)
    paths = list(OUT.glob("fold_*/*/readout_*.json"))
    assert len(paths) == 30
    for path in paths:
        r = read(path)
        key = r["arm"] if r["arm"] in ("A", "B") else f"{r['source']}/{r['arm']}"
        groups[key].extend(r["events"])
    scores = {key:patient_scores(rows) for key, rows in groups.items()}
    patients = sorted(scores["A"])
    assert all(sorted(v) == patients for v in scores.values())
    arrays = {k:np.array([v[p] for p in patients]) for k,v in scores.items()}
    deltas = {"B-A":arrays["B"]-arrays["A"]}
    for s in SOURCES:
        a, b, c, d = [arrays[k] for k in ("A", "B", f"{s}/C", f"{s}/D")]
        for name, v in {"D-C":d-c,"D-B":d-b,"C-A":c-a,"interaction":d-c-b+a}.items():
            deltas[f"{s}/{name}"] = v
    for arm in ("C", "D"):
        deltas[f"mixed-target/{arm}"] = arrays[f"mixed/{arm}"]-arrays[f"target/{arm}"]
    deltas["source_by_pooling"] = deltas["mixed/D-C"]-deltas["target/D-C"]
    rng = np.random.default_rng(20261109)
    indices = rng.integers(len(patients), size=(20000, len(patients)))
    contrasts = {k:dict(delta=float(v.mean()), CI95=np.quantile(v[indices].mean(1), [.025,.975]).tolist(),
                        patient_delta=dict(zip(patients,v.tolist()))) for k,v in deltas.items()}
    write(OUT / "summary.json", dict(status="unverified", protocol_hash=digest(OUT / "protocol.json"),
          numerical_repair_hash=digest(OUT / "implementation_repair.json"),
          results={k:dict(patient_macro_AP=float(np.mean(list(v.values()))), patient_AP=v,
                          event_fold_instances=len(groups[k])) for k,v in scores.items()}, contrasts=contrasts,
          limitations=["Reused development folds, post-hoc legacy checkpoint recipe choice; not fresh confirmation.",
                       "One SSL seed; variability unknown. No new encoder optimization.",
                       "Patient bootstrap descriptive; folds overlap; intervals not multiplicity-adjusted.",
                       "Known clinical start and offset-truncated up-to10s input; no propagation or EZ validation."]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("lock", "run"), required=True)
    args = parser.parse_args()
    lock() if args.stage == "lock" else run()
