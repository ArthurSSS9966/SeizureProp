"""Locked random-encoder attribution and independent-seed development controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

import run_external_ssl_source_controls as base
import run_onset_pooling_controls as pool
import run_onset_cross_pooling as cross

ROOT = base.ROOT
OUT = ROOT / "result/external_onset_random_seed_20261111"
SEEDS = (17, 29, 43)
NEW_SEEDS = (29, 43)
SOURCES = ("target", "mixed")
ARMS = ("C", "E")
STEPS = 16000
OBJECTIVE = "uniform_legacy"
DEVICE = base.DEVICE
read, write, digest, checkpoint = base.read, base.write, base.digest, base.checkpoint
now = pool.now


def environment() -> dict:
    import scipy
    import sklearn

    return dict(python=platform.python_version(), executable=sys.executable,
                torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(DEVICE),
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def immutable_json(path: Path, payload: dict) -> None:
    """Reuse a prior selection lock only if every immutable entry agrees."""
    if path.exists():
        assert read(path) == payload, path
    else:
        write(path, payload)


def folder(seed: int, fold: int, source: str) -> Path:
    return OUT / f"seed_{seed}/fold_{fold}/{source}"


def state_hash(model_or_state: torch.nn.Module | dict) -> str:
    state = model_or_state.state_dict() if isinstance(model_or_state, torch.nn.Module) else model_or_state
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        result.update(key.encode())
        result.update(str(value.dtype).encode())
        result.update(json.dumps(list(value.shape)).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def sampling_rngs(seed: int, fold: int) -> dict:
    return {
        "target": np.random.default_rng(seed + fold * 1000),
        "external": np.random.default_rng(200000 + fold * 1000 + seed),
    }


def source_at(source: str, step: int) -> str:
    assert source in SOURCES and 0 <= step < STEPS
    return "external" if source == "mixed" and step % 2 else "target"


def learning_rate(step: int) -> float:
    return 1e-4 * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / STEPS)))


def vector(saved: dict, arm: str) -> np.ndarray:
    assert arm in ARMS
    return pool.vector(saved, "C") if arm == "C" else cross.vector(saved, "E")


def matrix(data: dict, rows: list[dict], arm: str) -> tuple:
    x, y, people = [], [], []
    for row in rows:
        saved = data[row["recording"]]
        x.append(vector(saved, arm))
        y.extend(saved["labels"].tolist())
        people.extend([row["patient"]] * len(saved["labels"]))
    return np.concatenate(x), np.asarray(y), np.asarray(people)


def events(data: dict, rows: list[dict], arm: str, scaler: object, model: object) -> list[dict]:
    from sklearn.metrics import average_precision_score

    scored = []
    for row in rows:
        saved = data[row["recording"]]
        scores = model.decision_function(scaler.transform(vector(saved, arm)))
        labels = saved["labels"].numpy()
        scored.append(dict(patient=row["patient"], recording=row["recording"],
                           y=labels.tolist(), logits=scores.tolist(),
                           AP=float(average_precision_score(labels, scores))))
    return scored


def select(data: dict, training: list[dict], arm: str) -> dict:
    candidates = []
    for c in pool.GRID:
        splits, scored = [], []
        for held in pool.inner_groups(training):
            train_rows = [r for r in training if r["patient"] not in held]
            held_rows = [r for r in training if r["patient"] in held]
            scaler, model = pool.fit(*matrix(data, train_rows, arm), c)
            values = events(data, held_rows, arm, scaler, model)
            scored.extend(values)
            splits.append(dict(training_patients=sorted({r["patient"] for r in train_rows}),
                               heldout_patients=held, iterations=int(model.n_iter_[0]), events=values))
        candidates.append(dict(C=c, splits=splits,
            patient_macro_AP=float(np.mean(list(pool.patient_scores(scored).values())))))
    return dict(C=max(candidates, key=lambda x: x["patient_macro_AP"])["C"], candidates=candidates)


def historical_readout_paths() -> list[Path]:
    paths = []
    for fold in range(5):
        paths += [pool.OUT / f"fold_{fold}/target/readout_{arm}.json" for arm in ("A", "B")]
        for source in SOURCES:
            paths += [pool.OUT / f"fold_{fold}/{source}/readout_C.json",
                      cross.OUT / f"fold_{fold}/{source}/readout_E.json"]
    assert len(paths) == 30
    return paths


def assert_integrity(protocol: dict, waveforms: bool = True) -> None:
    for section in ("code_hashes", "parent_hashes", "historical_hashes"):
        for path, expected in protocol[section].items():
            assert digest(ROOT / path) == expected, (section, path)
    if waveforms:
        for recording, receipt in protocol["wave_receipts"].items():
            assert digest(Path(receipt["path"])) == receipt["sha256"], recording
    for parent, status in ((pool.OUT, "verified_validation_pooling_pilot"),
                           (cross.OUT, "verified_validation_cross_pooling_pilot"),
                           (base.OUT, "verified_validation_mechanism_pilot")):
        final = read(parent / "final_status.json")
        assert final["status"] == status
        assert final["summary_hash"] == digest(parent / "summary.json")


def checked() -> dict:
    protocol = read(OUT / "protocol.json")
    assert_integrity(protocol)
    assert environment() == protocol["environment"], "Execution environment changed after locking"
    immutable_json(OUT / "execution_environment.json", dict(
        protocol_hash=digest(OUT / "protocol.json"), environment=protocol["environment"]))
    return protocol


def lock() -> None:
    assert not (OUT / "protocol.json").exists(), "Never replace a locked protocol"
    pool.assert_hashes(read(pool.OUT / "protocol.json"))
    cross.assert_integrity(read(cross.OUT / "protocol.json"))
    old_protocol = read(base.OUT / "protocol.json")
    checks = read(OUT / "implementation_checks.json")
    assert checks["status"] == "passed" and not checks["clinical_validation_scored"]
    assert checks["runner_hash"] == digest(Path(__file__))
    assert checks["test_hash"] == digest(ROOT / "tests/test_onset_random_seed_controls.py")
    code = {Path(__file__).resolve(), ROOT / "tools/verify_onset_random_seed_controls.py",
            ROOT / "tools/supervise_onset_random_seed_controls.py",
            ROOT / "tools/launch_onset_random_seed_controls.ps1",
            ROOT / "tests/test_onset_random_seed_controls.py",
            ROOT / "docs/external_onset_random_seed_20261111.md"}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name)
            if path.is_absolute() and path.is_file() and path.resolve().is_relative_to(ROOT) and path.suffix == ".py":
                code.add(path.resolve())
    protected = historical_readout_paths()
    for directory in (pool.OUT, cross.OUT, base.OUT):
        protected += [directory / name for name in ("protocol.json", "summary.json", "final_status.json")]
    protected += [pool.OUT / "implementation_repair.json", pool.OUT / "feature_lock.json",
                  base.PARENT / "training_protocol.json", base.PARENT / "data_manifest.json",
                  OUT / "implementation_checks.json"]
    for fold in range(5):
        for source in SOURCES:
            protected += [base.OUT / f"fold_{fold}/{OBJECTIVE}/{source}/{name}"
                          for name in ("step_16000.pt", "complete.json", "history.json",
                                       "heldout_0.json", "heldout_8000.json", "heldout_16000.json")]
            protected += [pool.OUT / f"fold_{fold}/{source}/{name}"
                          for name in ("features.pt", "feature_receipt.json")]
    historical = read(ROOT / "result/repository_reset_20261108/baseline_hashes.json")
    historical = {k: v for k, v in historical.items() if k.startswith(("result/", "result\\"))}
    assert len(historical) == 98
    protocol = dict(
        scope="validation_only_random_and_seed_controls", created_at=now(),
        environment=environment(),
        historical_environment_comparison="Seed17 parent did not lock package versions; exact historical environment equivalence is unverified. Source code, raw caches and parent outputs are hash-bound.",
        seeds=list(SEEDS), new_seeds=list(NEW_SEEDS), objective=OBJECTIVE,
        sources=list(SOURCES), arms=list(ARMS), steps=STEPS,
        folds=old_protocol["folds"], inner_groups=read(pool.OUT / "protocol.json")["inner_groups"],
        C_grid=list(pool.GRID), feature_dimension=414,
        solver=dict(name="lbfgs", tol=1e-8, max_iter=5000, numerical_threads=1, random_state=20261024),
        optimizer=old_protocol["optimizer"], config=base.CONFIG,
        sampler="Original uniform_legacy; target RNG seed+1000*fold; external RNG 200000+seed+1000*fold",
        initialization="Original make_model(seed), identical seed within target/mixed and across fold initializations",
        snapshot_steps=[16000], checkpoint_interval=250, diagnostic_steps=[0, 8000, 16000],
        source_train_patients=old_protocol["source_train_patients"], source_reserved=old_protocol["source_reserved"],
        expected_new_trajectories=20, expected_new_trained_features=20,
        expected_random_features=15, expected_new_readouts=70, expected_inner_fits=840,
        expected_historical_readouts=30, random_readouts=30, trained_readouts=40,
        bootstrap=dict(seed=20261111, samples=20000, unit="patient after paired seed averaging", confidence=.95),
        primary="mixed-random/C", random_primary="seed_17/mixed-random/C",
        secondary="Both arms/source recipes versus matched random; mixed-target; E-C; matched physical-only",
        selection=read(pool.OUT / "protocol.json")["selection"],
        endpoint=read(pool.OUT / "protocol.json")["endpoint"],
        no_outer_test=True, no_patient_calibration=True, no_new_onset_encoder_gradients=True,
        historical_readouts={str(p.relative_to(ROOT)): digest(p) for p in historical_readout_paths()},
        code_hashes={str(p.relative_to(ROOT)): digest(p) for p in sorted(code)},
        parent_hashes={str(p.relative_to(ROOT)): digest(p) for p in protected},
        historical_hashes=historical, wave_receipts=old_protocol["wave_receipts"],
        limitations=["Reused development patients and post-hoc legacy recipe choice, not fresh confirmation.",
                     "Three SSL seeds estimate limited algorithmic variability; patients remain the bootstrap unit.",
                     "Patient bootstrap intervals are conditional on the three observed seeds, not joint uncertainty over unseen seeds.",
                     "Inner-heldout waveforms entered SSL but their labels never fit scaler/readout.",
                     "Mixed16k substitutes 8000 external updates for target updates; source/exposure interpretation stays fixed."])
    assert_integrity(protocol)
    write(OUT / "protocol.json", protocol)
    write(OUT / "status.json", dict(status="locked", time=now()))
    print("Locked 20 new SSL trajectories, 15 random controls and 70 new C/E readouts", flush=True)


@contextmanager
def owner_lock():
    path = OUT / "RUNNING.lock"
    with path.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def write_readout(seed: int, fold: int, source: str, arm: str) -> None:
    location = folder(seed, fold, source)
    path = location / f"readout_{arm}.json"
    feature_hash = digest(location / "features.pt")
    protocol_hash = digest(OUT / "protocol.json")
    if path.exists():
        record = read(path)
        assert record["protocol_hash"] == protocol_hash and record["feature_hash"] == feature_hash
        assert (record["seed"], record["fold"], record["source"], record["arm"]) == (seed, fold, source, arm)
        return
    training, validation, _ = base.pool_for(fold)
    data = torch.load(location / "features.pt", map_location="cpu", weights_only=False)
    selection = select(data, training, arm)
    scaler, model = pool.fit(*matrix(data, training, arm), selection["C"])
    write(path, dict(seed=seed, fold=fold, source=source, arm=arm, selection=selection,
        train_patients=sorted({r["patient"] for r in training}),
        validation_patients=sorted({r["patient"] for r in validation}),
        scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
        coefficient=model.coef_.tolist(), intercept=model.intercept_.tolist(),
        iterations=int(model.n_iter_[0]), events=events(data, validation, arm, scaler, model),
        protocol_hash=protocol_hash, feature_hash=feature_hash))
    count = len(list(OUT.glob("seed_*/fold_*/*/readout_*.json")))
    write(OUT / "status.json", dict(status="readouts", completed=count, total=70, time=now()))
    print(f"Readout {count}/70 seed{seed} fold{fold} {source}/{arm}", flush=True)


def extract_features(seed: int, fold: int, source: str) -> None:
    location = folder(seed, fold, source)
    receipt_path = location / "feature_receipt.json"
    feature_path = location / "features.pt"
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt["protocol_hash"] == digest(OUT / "protocol.json")
        assert receipt["feature_hash"] == digest(feature_path)
        assert (receipt["seed"], receipt["fold"], receipt["source"]) == (seed, fold, source)
        origin = location / ("initial.pt" if source == "random" else "step_16000.pt")
        assert receipt["checkpoint_hash"] == digest(origin)
        return
    model = base.make_model(seed).eval().requires_grad_(False)
    initial = state_hash(model)
    if source == "random":
        origin = location / "initial.pt"
        if not origin.exists():
            checkpoint(origin, dict(state=base.old.cpu_state(model), seed=seed, fold=fold,
                source=source, initial_state_hash=initial, protocol_hash=digest(OUT / "protocol.json")))
        else:
            saved = torch.load(origin, map_location="cpu", weights_only=False)
            assert saved["protocol_hash"] == digest(OUT / "protocol.json")
            assert state_hash(saved["state"]) == initial
        encoder_hash = initial
    else:
        origin = location / "step_16000.pt"
        saved = torch.load(origin, map_location=DEVICE, weights_only=False)
        assert saved["protocol_hash"] == digest(OUT / "protocol.json")
        assert (saved["seed"], saved["fold"], saved["source"]) == (seed, fold, source)
        model.load_state_dict(saved["state"])
        encoder_hash = digest(origin)
    training, validation, _ = base.pool_for(fold)
    data = pool.extract(model, training + validation)
    checkpoint(feature_path, data)
    write(receipt_path, dict(seed=seed, fold=fold, source=source,
        protocol_hash=digest(OUT / "protocol.json"), encoder_hash=encoder_hash,
        checkpoint_hash=digest(origin), initial_state_hash=initial,
        feature_hash=digest(feature_path), encoder_float32=True))
    del model, data
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Features seed{seed} fold{fold} {source}", flush=True)


def run_random() -> None:
    base.configure()
    protocol = checked()
    with owner_lock():
        for seed in SEEDS:
            for fold in range(5):
                extract_features(seed, fold, "random")
        initials = sorted(OUT.glob("seed_*/fold_*/random/initial.pt"))
        features = sorted(OUT.glob("seed_*/fold_*/random/features.pt"))
        assert len(initials) == len(features) == 15
        immutable_json(OUT / "random_representation_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in initials})
        immutable_json(OUT / "random_feature_lock.json", {str(p.relative_to(OUT)): digest(p) for p in features})
        for seed in SEEDS:
            for fold in range(5):
                for arm in ARMS:
                    write_readout(seed, fold, "random", arm)
        summarize("random")
        assert_integrity(protocol)
        write(OUT / "status.json", dict(status="awaiting_random_verification", time=now()))


def assert_random_verified() -> None:
    receipt = read(OUT / "random_final_status.json")
    assert receipt["status"] == "verified_validation_random_control_stage"
    assert receipt["protocol_hash"] == digest(OUT / "protocol.json")
    assert receipt["summary_hash"] == digest(OUT / "random_summary.json")
    for relative, expected in receipt["artifact_hashes"].items():
        assert digest(OUT / relative) == expected, relative


def update_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                pools: dict, rngs: dict, counts: dict, source: str,
                fold: int, step: int) -> tuple[dict, list[dict]]:
    """Execute the unchanged two-microbatch legacy update for a new seed."""
    key = source_at(source, step)
    ordinal = counts[key]
    lr = learning_rate(step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    block, plans = defaultdict(list), []
    for micro in range(2):
        plan = base.sample_plan(pools[key], ordinal * 2 + micro, bool(micro), rngs[key], OBJECTIVE)
        with base.old.autocast(DEVICE):
            loss, components = base.loss_on(model, pools[key], plan, OBJECTIVE,
                500000 + fold * 100000 + (0 if key == "target" else 10000000) + ordinal * 4 + micro * 2)
        assert torch.isfinite(loss)
        (loss / 2).backward()
        for name, value in {"loss": float(loss.detach()), **components}.items():
            block[f"{key}/{name}"].append(value)
        block[f"{key}/anchor_onset"].append(float(plan["phases"][0] == "onset"))
        plans.append(plan)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    assert torch.isfinite(norm)
    optimizer.step()
    counts[key] += 1
    return dict(block), plans


def plan_hashes_for(seed: int, fold: int, pools: dict, counts: dict) -> dict:
    rngs = sampling_rngs(seed, fold)
    hashes = {"target_first8000": hashlib.sha256(), "external": hashlib.sha256()}
    for key in pools:
        for ordinal in range(min(counts[key], 8000) * 2):
            plan = base.sample_plan(pools[key], ordinal, bool(ordinal % 2), rngs[key], OBJECTIVE)
            hashes["target_first8000" if key == "target" else "external"].update(json.dumps(plan, sort_keys=True).encode())
    return hashes


def fit(seed: int, fold: int, source: str) -> None:
    assert seed in NEW_SEEDS
    location = folder(seed, fold, source)
    done = location / "complete.json"
    protocol_hash = digest(OUT / "protocol.json")
    if done.exists():
        saved = read(done)
        assert saved["protocol_hash"] == protocol_hash
        assert (saved["seed"], saved["fold"], saved["source"]) == (seed, fold, source)
        assert saved["objective"] == OBJECTIVE
        assert set(saved["snapshots"]) == {"step_16000.pt"}
        expected_counts = {"target": 16000, "external": 0} if source == "target" else {"target": 8000, "external": 8000}
        assert saved["counts"] == expected_counts
        for name, expected in saved["snapshots"].items():
            assert digest(location / name) == expected
        return
    training, validation, external = base.pool_for(fold)
    pools = {"target": base.unlabeled(training), "external": base.unlabeled(external)}
    rngs = sampling_rngs(seed, fold)
    model = base.make_model(seed)
    initial = state_hash(model)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=1e-4, weight_decay=.01)
    start, history, coverage = 0, [], []
    counts, snapshots = {"target": 0, "external": 0}, {}
    resume = location / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location=DEVICE, weights_only=False)
        assert saved["protocol_hash"] == protocol_hash and saved["initial_state_hash"] == initial
        assert (saved["seed"], saved["fold"], saved["source"]) == (seed, fold, source)
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        base.old.restore_rng(saved["rng"])
        for key in rngs:
            rngs[key].bit_generator.state = saved["sampling_rng"][key]
        start, history, coverage, counts, snapshots = [saved[k] for k in ("step", "history", "coverage", "counts", "snapshots")]
    else:
        write(location / "heldout_0.json", base.heldout(model, base.unlabeled(validation), fold, OBJECTIVE))
    hashes = plan_hashes_for(seed, fold, pools, counts)
    block = defaultdict(list)
    began = time.monotonic()
    model.train()
    for step in range(start, STEPS):
        key = source_at(source, step)
        ordinal = counts[key]
        values, plans = update_step(model, optimizer, pools, rngs, counts, source, fold, step)
        for name, value in values.items():
            block[name].extend(value)
        for micro, plan in enumerate(plans):
            if ordinal < 8000:
                hashes["target_first8000" if key == "target" else "external"].update(json.dumps(plan, sort_keys=True).encode())
            if ordinal % 250 == 0:
                coverage.append(dict(step=step + 1, source=key, source_update=ordinal + 1, microbatch=micro, **plan))
        if (step + 1) % 250:
            continue
        item = dict(step=step + 1, lr=learning_rate(step), elapsed_this_process=time.monotonic() - began,
                    **{key: float(np.mean(value)) for key, value in block.items()})
        history.append(item)
        block.clear()
        if step + 1 in (8000, 16000):
            state = base.old.rng_state()
            write(location / f"heldout_{step + 1}.json", base.heldout(model, base.unlabeled(validation), fold, OBJECTIVE))
            base.old.restore_rng(state)
            model.train()
        if step + 1 == STEPS:
            name = "step_16000.pt"
            checkpoint(location / name, dict(state=base.old.cpu_state(model), seed=seed, fold=fold,
                source=source, objective=OBJECTIVE, step=STEPS, counts=counts.copy(),
                initial_state_hash=initial, protocol_hash=protocol_hash))
            snapshots[name] = digest(location / name)
        checkpoint(resume, dict(state=base.old.cpu_state(model), optimizer=optimizer.state_dict(),
            rng=base.old.rng_state(), sampling_rng={k: r.bit_generator.state for k, r in rngs.items()},
            step=step + 1, history=history, coverage=coverage, counts=counts, snapshots=snapshots,
            seed=seed, fold=fold, source=source, initial_state_hash=initial, protocol_hash=protocol_hash))
        write(location / "history.json", history)
        write(OUT / "status.json", dict(status="training", seed=seed, fold=fold, source=source,
            step=step + 1, steps=STEPS, completed_trajectories=len(list(OUT.glob("seed_*/fold_*/*/complete.json"))),
            total_trajectories=20, time=now()))
        print(f"SSL seed{seed} fold{fold} {source} {step + 1}/{STEPS} {item}", flush=True)
    write(done, dict(seed=seed, fold=fold, source=source, objective=OBJECTIVE,
        protocol_hash=protocol_hash, initial_state_hash=initial, snapshots=snapshots, counts=counts,
        plan_digests={k: h.hexdigest() for k, h in hashes.items()}, coverage=coverage,
        training_patients=sorted({r["patient"] for r in training}),
        external_patients=sorted({r["patient"] for r in external}) if source == "mixed" else [],
        clinical_contact_labels_used=False))
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()


def lock_representations() -> None:
    entries = dict(read(OUT / "random_representation_lock.json"))
    for seed in SEEDS:
        for fold in range(5):
            for source in SOURCES:
                path = (base.OUT / f"fold_{fold}/{OBJECTIVE}/{source}/step_16000.pt"
                        if seed == 17 else folder(seed, fold, source) / "step_16000.pt")
                if seed != 17:
                    complete = read(path.parent / "complete.json")
                    assert complete["snapshots"][path.name] == digest(path)
                    expected = {"target": 16000, "external": 0} if source == "target" else {"target": 8000, "external": 8000}
                    assert complete["counts"] == expected
                entries[str(path.relative_to(ROOT))] = digest(path)
    assert len(entries) == 45
    path = OUT / "representation_lock.json"
    if path.exists():
        assert read(path) == entries
    else:
        write(path, entries)


def train() -> None:
    base.configure()
    protocol = checked()
    assert_random_verified()
    with owner_lock():
        for seed in NEW_SEEDS:
            for fold in range(5):
                for source in SOURCES:
                    fit(seed, fold, source)
                    assert_integrity(protocol, waveforms=False)
        lock_representations()
        write(OUT / "status.json", dict(status="representations_locked", time=now()))


def readouts() -> None:
    base.configure()
    protocol = checked()
    assert_random_verified()
    with owner_lock():
        lock_representations()
        for seed in NEW_SEEDS:
            for fold in range(5):
                for source in SOURCES:
                    extract_features(seed, fold, source)
        features = sorted(OUT.glob("seed_*/fold_*/*/features.pt"))
        assert len(features) == 35
        immutable_json(OUT / "feature_lock.json", {str(p.relative_to(OUT)): digest(p) for p in features})
        for seed in NEW_SEEDS:
            for fold in range(5):
                for source in SOURCES:
                    for arm in ARMS:
                        write_readout(seed, fold, source, arm)
        summarize("full")
        assert_integrity(protocol)
        write(OUT / "status.json", dict(status="awaiting_full_verification", time=now()))


def summarize(stage: str) -> None:
    assert stage in ("random", "full")
    groups = defaultdict(list)
    paths = list(OUT.glob("seed_*/fold_*/random/readout_*.json"))
    assert len(paths) == 30
    if stage == "full":
        trained = [p for p in OUT.glob("seed_*/fold_*/*/readout_*.json") if p.parent.name != "random"]
        assert len(trained) == 40
        paths += trained
    for path in paths:
        record = read(path)
        groups[f"seed_{record['seed']}/{record['source']}/{record['arm']}"].extend(record["events"])
    for path in historical_readout_paths():
        record = read(path)
        key = record["arm"] if record["arm"] in ("A", "B") else f"seed_17/{record['source']}/{record['arm']}"
        groups[key].extend(record["events"])
    scores = {key: pool.patient_scores(value) for key, value in groups.items()}
    people = sorted(scores["A"])
    assert len(people) == 12 and all(sorted(x) == people for x in scores.values())
    arrays = {key: np.array([value[p] for p in people]) for key, value in scores.items()}
    results = {key: dict(patient_AP=value, patient_macro_AP=float(np.mean(list(value.values()))),
                        event_fold_instances=len(groups[key])) for key, value in scores.items()}
    seed_means, differences = {}, {}
    if stage == "random":
        for source in SOURCES:
            for arm in ARMS:
                differences[f"seed_17/{source}-random/{arm}"] = arrays[f"seed_17/{source}/{arm}"] - arrays[f"seed_17/random/{arm}"]
        for seed in SEEDS:
            for arm in ARMS:
                differences[f"seed_{seed}/random-physical/{arm}"] = arrays[f"seed_{seed}/random/{arm}"] - arrays["A" if arm == "C" else "B"]
    else:
        means = {}
        for source in (*SOURCES, "random"):
            for arm in ARMS:
                key = f"{source}/{arm}"
                values = np.stack([arrays[f"seed_{seed}/{key}"] for seed in SEEDS])
                means[key] = values.mean(0)
                seed_means[key] = dict(patient_AP=dict(zip(people, means[key].tolist())),
                    patient_macro_AP=float(values.mean()),
                    seed_AP={str(seed): float(v.mean()) for seed, v in zip(SEEDS, values)},
                    seed_SD=float(values.mean(1).std(ddof=1)))
        for source in SOURCES:
            for arm in ARMS:
                differences[f"{source}-random/{arm}"] = means[f"{source}/{arm}"] - means[f"random/{arm}"]
        for arm in ARMS:
            differences[f"mixed-target/{arm}"] = means[f"mixed/{arm}"] - means[f"target/{arm}"]
        for source in (*SOURCES, "random"):
            differences[f"{source}/E-C"] = means[f"{source}/E"] - means[f"{source}/C"]
            for arm in ARMS:
                differences[f"{source}-physical/{arm}"] = means[f"{source}/{arm}"] - arrays["A" if arm == "C" else "B"]
    draws = np.random.default_rng(20261111).integers(len(people), size=(20000, len(people)))
    contrasts = {key: dict(delta=float(value.mean()),
        CI95=np.quantile(value[draws].mean(1), [.025, .975]).tolist(),
        patient_delta=dict(zip(people, value.tolist()))) for key, value in differences.items()}
    if stage == "full":
        for key, contrast in contrasts.items():
            left, right = key.split("/")
            per_seed = {}
            for seed in SEEDS:
                if right == "E-C":
                    delta = arrays[f"seed_{seed}/{left}/E"] - arrays[f"seed_{seed}/{left}/C"]
                else:
                    source_a, source_b = left.split("-")
                    reference = (arrays["A" if right == "C" else "B"] if source_b == "physical"
                                 else arrays[f"seed_{seed}/{source_b}/{right}"])
                    delta = arrays[f"seed_{seed}/{source_a}/{right}"] - reference
                per_seed[str(seed)] = float(delta.mean())
            contrast["seed_delta"] = per_seed
            contrast["seed_SD"] = float(np.std(list(per_seed.values()), ddof=1))
    write(OUT / ("random_summary.json" if stage == "random" else "summary.json"),
        dict(status="unverified", stage=stage, protocol_hash=digest(OUT / "protocol.json"),
             primary="seed_17/mixed-random/C" if stage == "random" else "mixed-random/C",
             results=results, seed_means=seed_means, contrasts=contrasts,
             limitations=read(OUT / "protocol.json")["limitations"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("lock", "random", "train", "readouts", "run"))
    args = parser.parse_args()
    if args.stage == "lock":
        lock()
    elif args.stage == "random":
        run_random()
    elif args.stage == "train":
        train()
    elif args.stage == "readouts":
        readouts()
    else:
        train()
        readouts()
