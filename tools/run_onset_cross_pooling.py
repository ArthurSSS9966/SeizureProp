"""Complete the modality-pooling factorial from immutable verified features."""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score
import torch

import run_onset_pooling_controls as parent

ROOT = parent.ROOT
PARENT = parent.OUT
OUT = ROOT / "result/external_onset_cross_pooling_20261111"
ARMS = ("E", "F")
SOURCES = ("target", "mixed")
read, write, digest = parent.read, parent.write, parent.digest


def vector(saved: dict, arm: str) -> np.ndarray:
    """Keep the learned/physical column ordering and dimension of parent C/D."""
    if arm not in ARMS:
        raise ValueError(arm)
    bins = saved["support"]["bins"]
    learned = parent.pool(saved["learned"], bins, "global" if arm == "E" else "bins")
    physical = parent.pool(saved["physical"], bins, "bins" if arm == "E" else "global")
    flags = torch.tensor([bool(ids) for ids in bins], dtype=torch.float32).expand(len(saved["labels"]), -1)
    result = torch.cat((learned, physical, flags), -1).numpy().astype(np.float64)
    assert result.shape == (len(saved["labels"]), 414) and np.isfinite(result).all()
    return result


def matrix(data: dict, rows: list[dict], arm: str) -> tuple:
    x, y, patients = [], [], []
    for row in rows:
        saved = data[row["recording"]]
        x.append(vector(saved, arm))
        y.extend(saved["labels"].tolist())
        patients.extend([row["patient"]] * len(saved["labels"]))
    return np.concatenate(x), np.asarray(y), np.asarray(patients)


def events(data: dict, rows: list[dict], arm: str, scaler: object, clf: object) -> list[dict]:
    output = []
    for row in rows:
        saved = data[row["recording"]]
        scores = clf.decision_function(scaler.transform(vector(saved, arm)))
        y = saved["labels"].numpy()
        output.append(dict(patient=row["patient"], recording=row["recording"],
                           y=y.tolist(), logits=scores.tolist(), AP=float(average_precision_score(y, scores))))
    return output


def select(data: dict, training: list[dict], arm: str) -> dict:
    candidates = []
    for c in parent.GRID:
        splits, held_events = [], []
        for group in parent.inner_groups(training):
            fit_rows = [r for r in training if r["patient"] not in group]
            held_rows = [r for r in training if r["patient"] in group]
            scaler, clf = parent.fit(*matrix(data, fit_rows, arm), c)
            scored = events(data, held_rows, arm, scaler, clf)
            held_events.extend(scored)
            splits.append(dict(training_patients=sorted({r["patient"] for r in fit_rows}),
                               heldout_patients=group, iterations=int(clf.n_iter_[0]), events=scored))
        candidates.append(dict(C=c, splits=splits,
            patient_macro_AP=float(np.mean(list(parent.patient_scores(held_events).values())))))
    return dict(C=max(candidates, key=lambda x:x["patient_macro_AP"])["C"], candidates=candidates)


def assert_integrity(protocol: dict) -> None:
    for section in ("code_hashes", "parent_hashes", "feature_hashes", "historical_hashes"):
        for relative, sha in protocol[section].items():
            assert digest(ROOT / relative) == sha, (section, relative)
    final = read(PARENT / "final_status.json")
    assert final["status"] == "verified_validation_pooling_pilot"
    assert final["summary_hash"] == digest(PARENT / "summary.json")
    assert final["implementation_repair_hash"] == digest(PARENT / "implementation_repair.json")


def lock() -> None:
    assert not (OUT / "protocol.json").exists(), "Do not overwrite a locked protocol"
    parent_protocol = read(PARENT / "protocol.json")
    parent.assert_hashes(parent_protocol)
    final = read(PARENT / "final_status.json")
    assert final["status"] == "verified_validation_pooling_pilot"
    assert final["summary_hash"] == digest(PARENT / "summary.json")
    features = {}
    for relative, sha in read(PARENT / "feature_lock.json").items():
        path = PARENT / relative
        assert digest(path) == sha
        features[str(path.relative_to(ROOT))] = sha
    assert len(features) == 10
    preserved = [PARENT / n for n in ("protocol.json", "implementation_repair.json", "final_status.json",
                                    "summary.json", "feature_lock.json")]
    prior_readouts = sorted(PARENT.glob("fold_*/*/readout_*.json"))
    assert len(prior_readouts) == 30
    preserved += prior_readouts
    historical = read(ROOT / "result/repository_reset_20261108/baseline_hashes.json")
    historical = {k:v for k,v in historical.items() if k.startswith("result/") or k.startswith("result\\")}
    assert len(historical) == 98
    code = {Path(__file__).resolve(), ROOT / "tools/verify_onset_cross_pooling.py",
            ROOT / "tests/test_onset_cross_pooling.py", ROOT / "docs/external_onset_cross_pooling_20261111.md"}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name)
            if path.is_absolute() and path.is_file() and path.resolve().is_relative_to(ROOT) and path.suffix == ".py":
                code.add(path.resolve())
    protocol = dict(scope="validation_only_cross_pooling", created_at=parent.now(), seed=17,
        folds=parent_protocol["folds"], sources=list(SOURCES), arms={
            "C":"physical global, learned global (immutable parent)",
            "D":"physical bins, learned bins (immutable parent)",
            "E":"physical bins, learned global (new primary candidate)",
            "F":"physical global, learned bins (new attribution control)"},
        C_grid=list(parent.GRID), inner_groups=parent_protocol["inner_groups"], feature_dimension=414,
        solver=dict(name="lbfgs", tol=1e-8, max_iter=5000, numerical_threads=1, random_state=20261024),
        selection=parent_protocol["selection"], endpoint=parent_protocol["endpoint"],
        support="Unchanged cached sample-aligned windows, bin indices, empty-bin padding and flags from verified parent",
        primary="mixed/E-C", secondary="target/E-C; source-specific F-C,D-E,D-F,E-B,interaction=D-E-F+C; mixed-target E and F",
        bootstrap=dict(seed=20261111, samples=20000, unit="patient", confidence=0.95),
        expected_new_readouts=20, expected_inner_fits=240, expected_historical_readouts=30,
        no_new_ssl=True, no_outer_test=True, no_encoder_replay=True,
        limitations=["Repeated development folds and post-hoc experiment proposal; not fresh confirmation.",
                     "One frozen SSL seed; seed variability unknown. No new random encoder control.",
                     "Inner-heldout waveforms entered original SSL, but heldout labels never enter readout fitting.",
                     "Each arm selects C internally, so contrasts compare summary-plus-readout pipelines, not a fixed coefficient model."],
        code_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(code)},
        parent_hashes={str(p.relative_to(ROOT)):digest(p) for p in preserved},
        feature_hashes=features, historical_hashes=historical)
    assert_integrity(protocol)
    write(OUT / "protocol.json", protocol)
    write(OUT / "status.json", dict(status="locked", time=parent.now()))
    print("Locked 20 new crossed readouts; 10 feature caches and 30 historical readouts reused", flush=True)


def run() -> None:
    torch.set_num_threads(4)
    protocol = read(OUT / "protocol.json")
    assert_integrity(protocol)
    with (OUT / "RUNNING.lock").open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        for fold in range(5):
            train, validation, _ = parent.base.pool_for(fold)
            for source in SOURCES:
                feature_path = PARENT / f"fold_{fold}/{source}/features.pt"
                data = torch.load(feature_path, map_location="cpu", weights_only=False)
                assert set(data) == {r["recording"] for r in train + validation}
                for arm in ARMS:
                    destination = OUT / f"fold_{fold}/{source}/readout_{arm}.json"
                    if destination.exists():
                        prior = read(destination)
                        assert prior["protocol_hash"] == digest(OUT / "protocol.json")
                        assert prior["feature_hash"] == digest(feature_path)
                        continue
                    selection = select(data, train, arm)
                    scaler, clf = parent.fit(*matrix(data, train, arm), selection["C"])
                    result = dict(fold=fold, source=source, arm=arm, selection=selection,
                        train_patients=sorted({r["patient"] for r in train}),
                        validation_patients=sorted({r["patient"] for r in validation}),
                        scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                        coefficient=clf.coef_.tolist(), intercept=clf.intercept_.tolist(), iterations=int(clf.n_iter_[0]),
                        events=events(data, validation, arm, scaler, clf),
                        protocol_hash=digest(OUT / "protocol.json"), feature_hash=digest(feature_path))
                    write(destination, result)
                    completed = len(list(OUT.glob("fold_*/*/readout_*.json")))
                    write(OUT / "status.json", dict(status="readouts", completed=completed, total=20, time=parent.now()))
                    print(f"Readout {completed}/20 fold{fold} {source} {arm} C={selection['C']}", flush=True)
        summarize()
        assert_integrity(protocol)
        write(OUT / "status.json", dict(status="awaiting_independent_verification", time=parent.now()))
    finally:
        (OUT / "RUNNING.lock").unlink()


def summarize() -> None:
    groups = defaultdict(list)
    paths = list(OUT.glob("fold_*/*/readout_*.json"))
    assert len(paths) == 20
    for path in paths + list(PARENT.glob("fold_*/*/readout_*.json")):
        record = read(path)
        arm = record["arm"]
        key = arm if arm in ("A", "B") else f"{record['source']}/{arm}"
        groups[key].extend(record["events"])
    scores = {k:parent.patient_scores(v) for k,v in groups.items()}
    people = sorted(scores["A"])
    assert all(sorted(v) == people for v in scores.values())
    values = {k:np.array([v[p] for p in people]) for k,v in scores.items()}
    deltas = {}
    for source in SOURCES:
        c,d,e,f = [values[f"{source}/{arm}"] for arm in "CDEF"]
        for name,v in {"E-C":e-c,"F-C":f-c,"D-E":d-e,"D-F":d-f,"E-B":e-values["B"],
                       "interaction":d-e-f+c}.items():
            deltas[f"{source}/{name}"] = v
    for arm in ARMS:
        deltas[f"mixed-target/{arm}"] = values[f"mixed/{arm}"]-values[f"target/{arm}"]
    indices = np.random.default_rng(20261111).integers(len(people), size=(20000,len(people)))
    contrasts = {k:dict(delta=float(v.mean()), CI95=np.quantile(v[indices].mean(1),[.025,.975]).tolist(),
                       patient_delta=dict(zip(people,v.tolist()))) for k,v in deltas.items()}
    write(OUT / "summary.json", dict(status="unverified", protocol_hash=digest(OUT / "protocol.json"),
        primary="mixed/E-C", results={k:dict(patient_AP=v,patient_macro_AP=float(np.mean(list(v.values()))),
            event_fold_instances=len(groups[k])) for k,v in scores.items()}, contrasts=contrasts,
        limitations=read(OUT / "protocol.json")["limitations"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("lock", "run"))
    args = parser.parse_args()
    lock() if args.stage == "lock" else run()
