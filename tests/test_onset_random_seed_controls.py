"""Pre-lock controls: feature semantics, source pairing and training-only resume."""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

import run_onset_random_seed_controls as study


def test_feature_columns() -> None:
    """C/E differ only in physical pooling, with explicit empty-bin flags."""
    saved = dict(
        learned=torch.arange(2 * 6 * 128).reshape(2, 6, 128).float(),
        physical=torch.arange(2 * 6 * 9).reshape(2, 6, 9).float(),
        labels=torch.tensor([0, 1]), support=dict(bins=[[0], [1, 2], [3, 4, 5]]),
    )
    learned = saved["learned"].numpy()
    physical = saved["physical"].numpy()
    common = np.concatenate((learned[:, 0], learned[:, -1], learned.mean(1)), axis=-1)
    global_physical = np.concatenate((physical[:, 0], physical[:, -1], physical.mean(1)), axis=-1)
    binned_physical = np.concatenate((physical[:, 0], physical[:, 1:3].mean(1), physical[:, 3:].mean(1)), axis=-1)
    for arm, expected in (("C", global_physical), ("E", binned_physical)):
        actual = study.vector(saved, arm)
        assert actual.dtype == np.float64 and actual.shape == (2, 414)
        np.testing.assert_array_equal(actual[:, :384], common)
        np.testing.assert_array_equal(actual[:, 384:411], expected)
        np.testing.assert_array_equal(actual[:, 411:], np.ones((2, 3)))
    saved["learned"] = saved["learned"][:, :1]
    saved["physical"] = saved["physical"][:, :1]
    saved["support"]["bins"] = [[0], [], []]
    e = study.vector(saved, "E")
    np.testing.assert_array_equal(e[:, 393:411], np.zeros((2, 18)))
    np.testing.assert_array_equal(e[:, 411:], [[1, 0, 0], [1, 0, 0]])


def test_stream_pairing() -> dict:
    """Source interleaving must not change the target plan stream."""
    training, _, external = study.base.pool_for(0)
    pools = {"target": study.base.unlabeled(training), "external": study.base.unlabeled(external)}
    allowed = {"patient", "recording", "channels", "samples", "raw_cache", "onset_seconds", "offset_seconds"}
    assert all(set(row) == allowed for rows in pools.values() for row in rows)
    seed_digests = {}
    for seed in study.SEEDS:
        reference_rng = study.sampling_rngs(seed, 0)["target"]
        reference = [study.base.sample_plan(pools["target"], i, bool(i % 2), reference_rng, study.OBJECTIVE)
                     for i in range(80)]
        rngs, counts, observed = study.sampling_rngs(seed, 0), {"target": 0, "external": 0}, []
        for step in range(80):
            key = study.source_at("mixed", step)
            for micro in range(2):
                plan = study.base.sample_plan(pools[key], counts[key] * 2 + micro, bool(micro), rngs[key], study.OBJECTIVE)
                if key == "target":
                    observed.append(plan)
            counts[key] += 1
        assert observed == reference and counts == {"target": 40, "external": 40}
        seed_digests[str(seed)] = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    assert len(set(seed_digests.values())) == 3
    return dict(seed_plan_digests=seed_digests, paired_target_microbatch_plans=80, clinical_label_whitelist=True)


def test_independent_verifier() -> None:
    """The separate verifier reproduces synthetic sampling and feature semantics."""
    import verify_onset_random_seed_controls as verifier

    rows = [dict(patient="synthetic", recording="synthetic_event", channels=32, samples=256 * 250,
                 onset_seconds=120.2, offset_seconds=145.5)]
    for seed in study.SEEDS:
        first, second = np.random.default_rng(seed), np.random.default_rng(seed)
        for ordinal in range(30):
            expected = study.base.sample_plan(rows, ordinal, bool(ordinal % 2), first, study.OBJECTIVE)
            assert verifier.independent_plan(rows, ordinal, second) == expected
    saved = dict(learned=torch.arange(3 * 3 * 128).reshape(3, 3, 128).float(),
                 physical=torch.arange(3 * 3 * 9).reshape(3, 3, 9).float(),
                 labels=torch.tensor([1, 0, 1]), support=dict(bins=[[0], [1, 2], []]))
    for arm in study.ARMS:
        np.testing.assert_array_equal(verifier.vectors(saved, arm), study.vector(saved, arm))
    assert verifier.independent_ap(np.array([1, 0, 1, 0]), np.zeros(4)) == .5
    state = {"a": torch.arange(3).float(), "z": torch.ones(2, 4)}
    assert verifier.state_digest(state) == study.state_hash(state)


def test_resume_identity_guards() -> None:
    """A hash-compatible cached artifact from the wrong arm/seed must fail."""
    with tempfile.TemporaryDirectory(prefix="onset_control_checks_") as directory:
        with patch.object(study, "OUT", Path(directory)):
            study.write(study.OUT / "protocol.json", {})
            location = study.folder(29, 0, "target")
            location.mkdir(parents=True)
            (location / "step_16000.pt").write_bytes(b"synthetic checkpoint")
            complete = dict(seed=29, fold=0, source="target", objective=study.OBJECTIVE,
                            counts=dict(target=16000, external=0),
                            protocol_hash=study.digest(study.OUT / "protocol.json"),
                            snapshots={"step_16000.pt": study.digest(location / "step_16000.pt")})
            study.write(location / "complete.json", complete)
            study.fit(29, 0, "target")
            for field, invalid in (("seed", 43), ("source", "mixed"), ("objective", "other"),
                                   ("counts", dict(target=8000, external=8000))):
                study.write(location / "complete.json", {**complete, field: invalid})
                try:
                    study.fit(29, 0, "target")
                except AssertionError:
                    pass
                else:
                    raise AssertionError(f"Invalid completed {field} was reused")
            (location / "features.pt").write_bytes(b"synthetic features")
            record = dict(seed=29, fold=0, source="target", arm="C",
                          feature_hash=study.digest(location / "features.pt"),
                          protocol_hash=study.digest(study.OUT / "protocol.json"))
            study.write(location / "readout_C.json", record)
            study.write_readout(29, 0, "target", "C")
            study.write(location / "readout_C.json", {**record, "arm": "E"})
            try:
                study.write_readout(29, 0, "target", "C")
            except AssertionError:
                pass
            else:
                raise AssertionError("Cached wrong-arm readout was reused")


def test_seed17_historical_plan_compatibility() -> dict:
    """Replay plans, not waveforms or fits, against all original receipts."""
    observed = {}
    for fold in range(5):
        training, _, external = study.base.pool_for(fold)
        pools = {"target": study.base.unlabeled(training), "external": study.base.unlabeled(external)}
        hashes = study.plan_hashes_for(17, fold, pools, {"target": 8000, "external": 8000})
        actual = {key: value.hexdigest() for key, value in hashes.items()}
        for source in study.SOURCES:
            path = study.base.OUT / f"fold_{fold}/{study.OBJECTIVE}/{source}/complete.json"
            receipt = study.read(path)
            assert receipt["plan_digests"]["target_first8000"] == actual["target_first8000"]
            expected_external = actual["external"] if source == "mixed" else hashlib.sha256().hexdigest()
            assert receipt["plan_digests"]["external"] == expected_external
        observed[str(fold)] = actual
    return observed


def assert_nested_equal(a: object, b: object) -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            assert_nested_equal(left, right)
    else:
        assert a == b


def test_gpu_resume() -> dict:
    """Use training-only waveforms to verify optimizer, global and sampler RNG."""
    study.base.configure()
    training, _, external = study.base.pool_for(0)
    # A small eight-channel training fixture exercises the production update;
    # it never writes a fit checkpoint or scores a clinical validation patient.
    pools = {key: [dict(study.base.unlabeled([rows[0]])[0], channels=8)]
             for key, rows in (("target", training), ("external", external))}
    initial_hashes = {}
    for seed in study.SEEDS:
        initial = study.base.make_model(seed)
        initial_hashes[str(seed)] = study.state_hash(initial)
        repeated = study.base.make_model(seed)
        assert initial_hashes[str(seed)] == study.state_hash(repeated)
        del initial, repeated
    assert len(set(initial_hashes.values())) == 3
    model = study.base.make_model(29).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.01)
    rngs, counts = study.sampling_rngs(29, 0), {"target": 0, "external": 0}
    frozen_before = {key: value.detach().clone() for key, value in model.named_parameters() if not value.requires_grad}
    study.update_step(model, optimizer, pools, rngs, counts, "mixed", 0, 0)
    gradients = {
        "tokenizer": sum(float(p.grad.abs().sum()) for p in model.tokenizer.parameters() if p.grad is not None),
        "channel": sum(float(p.grad.abs().sum()) for block in model.blocks for p in block.channel.parameters() if p.grad is not None),
        "time": sum(float(p.grad.abs().sum()) for block in model.blocks for p in block.time.parameters() if p.grad is not None),
    }
    assert all(math.isfinite(value) and value > 0 for value in gradients.values())
    assert all(p.grad is None for p in model.identity.parameters())
    assert all(p.grad is None for p in model.onset.parameters()) and model.identity_gate.grad is None
    for key, value in model.named_parameters():
        if key in frozen_before:
            assert torch.equal(value, frozen_before[key])
    study.update_step(model, optimizer, pools, rngs, counts, "mixed", 0, 1)
    buffer = io.BytesIO()
    torch.save(dict(state=study.base.old.cpu_state(model), optimizer=optimizer.state_dict(),
                    rng=study.base.old.rng_state(), counts=copy.deepcopy(counts),
                    sampling_rng={key: copy.deepcopy(rng.bit_generator.state) for key, rng in rngs.items()}), buffer)
    expected_values, expected_plans = study.update_step(model, optimizer, pools, rngs, counts, "mixed", 0, 2)
    expected_state = copy.deepcopy(study.base.old.cpu_state(model))
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_rng = copy.deepcopy(study.base.old.rng_state())
    expected_sampling = {key: copy.deepcopy(rng.bit_generator.state) for key, rng in rngs.items()}
    buffer.seek(0)
    saved = torch.load(buffer, map_location=study.DEVICE, weights_only=False)
    resumed = study.base.make_model(29).train()
    resumed.load_state_dict(saved["state"])
    resumed_optimizer = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=1e-4, weight_decay=.01)
    resumed_optimizer.load_state_dict(saved["optimizer"])
    resumed_rngs = study.sampling_rngs(29, 0)
    for key in resumed_rngs:
        resumed_rngs[key].bit_generator.state = saved["sampling_rng"][key]
    study.base.old.restore_rng(saved["rng"])
    values, plans = study.update_step(resumed, resumed_optimizer, pools, resumed_rngs, saved["counts"], "mixed", 0, 2)
    assert plans == expected_plans and values == expected_values and counts == saved["counts"]
    assert_nested_equal(expected_state, resumed.state_dict())
    assert_nested_equal(expected_optimizer, resumed_optimizer.state_dict())
    assert_nested_equal(expected_rng, study.base.old.rng_state())
    assert_nested_equal(expected_sampling, {key: rng.bit_generator.state for key, rng in resumed_rngs.items()})
    del model, resumed, optimizer, resumed_optimizer
    torch.cuda.empty_cache()
    return dict(initial_state_hashes=initial_hashes, gradients=gradients,
                deterministic_optimizer_global_sampler_resume=True,
                frozen_identity_and_onset_unchanged=True, training_only_updates=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Run training-only GPU resume checks and write the pre-lock receipt")
    args = parser.parse_args()
    assert not (study.OUT / "protocol.json").exists(), "Pre-lock tests must not change a locked study receipt"
    started = time.monotonic()
    test_feature_columns()
    test_independent_verifier()
    test_resume_identity_guards()
    paired = test_stream_pairing()
    compatibility = test_seed17_historical_plan_compatibility()
    if args.gpu:
        gpu = test_gpu_resume()
        receipt = dict(status="passed", clinical_validation_scored=False,
                       feature_columns_414=True, matched_sampling=paired,
                       independent_verifier_synthetic=True, cached_stage_identity_guards=True,
                       historical_seed17_plan_compatibility=compatibility, gpu=gpu,
                       seconds=time.monotonic() - started, environment=study.environment(),
                       runner_hash=study.digest(Path(study.__file__)), test_hash=study.digest(Path(__file__)))
        study.write(study.OUT / "implementation_checks.json", receipt)
        print(json.dumps(receipt, indent=2))
    else:
        print("Feature columns, paired streams and five-fold original seed17 plan digests passed; GPU receipt not written.")
