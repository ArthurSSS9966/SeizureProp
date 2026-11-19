"""Independent reductions, readout refits and new-feature GPU replays only."""
from __future__ import annotations

from collections import defaultdict
import math
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

import run_onset_pooling_controls as study


def ap(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold-group average precision, including exact prediction ties."""
    order = np.argsort(-scores, kind="stable")
    labels, values = y[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(values)), len(values)-1]
    hits = labels.cumsum()[ends]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / (ends+1)) / labels.sum())


def vectors(saved: dict, arm: str) -> np.ndarray:
    pieces = []
    fields = ["learned", "physical"] if arm in ("C", "D") else ["physical"]
    for field in fields:
        seq = saved[field]
        if arm in ("A", "C"):
            selected = [seq[:, 0], seq[:, -1], torch.mean(seq, dim=1)]
        else:
            selected = []
            for ids in saved["support"]["bins"]:
                selected.append(torch.mean(seq[:, ids], dim=1) if ids else torch.zeros_like(seq[:, 0]))
        pieces.extend(item.numpy().astype(np.float64) for item in selected)
    flags = np.tile([bool(ids) for ids in saved["support"]["bins"]], (len(saved["labels"]), 1))
    return np.concatenate([*pieces, flags], axis=1)


def refit(data: dict, rows: list[dict], arm: str, c: float) -> tuple:
    x = np.concatenate([vectors(data[r["recording"]], arm) for r in rows])
    y = np.concatenate([data[r["recording"]]["labels"].numpy() for r in rows])
    people = np.concatenate([[r["patient"]]*len(data[r["recording"]]["labels"]) for r in rows])
    weights = np.ones(len(y), dtype=float)
    for patient in np.unique(people):
        mask = people == patient
        weights[mask] = 1. / mask.sum()
    weights *= len(y)/weights.sum()
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(x, sample_weight=weights)
    # Also verify the scaler's weighted population moments independently.
    mean = np.average(x, weights=weights, axis=0)
    np.testing.assert_allclose(scaler.mean_, mean, atol=1e-10)
    np.testing.assert_allclose(scaler.var_, np.average((x-mean)**2, weights=weights, axis=0), atol=1e-10)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, tol=1e-8, random_state=20261024)
    with threadpool_limits(limits=1):
        model.fit(scaler.transform(x), y, sample_weight=weights)
    assert model.n_iter_[0] < 5000
    return scaler, model


def verify_events(data: dict, rows: list[dict], arm: str, scaler: StandardScaler,
                  model: LogisticRegression, saved_events: list[dict]) -> list[dict]:
    expected = {r["recording"]:r for r in rows}
    assert {r["recording"] for r in saved_events} == set(expected)
    for event in saved_events:
        row = expected[event["recording"]]
        assert event["patient"] == row["patient"] and event["y"] == row["onset_target"]
        scores = model.decision_function(scaler.transform(vectors(data[row["recording"]], arm)))
        np.testing.assert_allclose(scores, event["logits"], atol=1e-9, rtol=1e-9)
        assert abs(ap(np.array(event["y"]), scores)-event["AP"]) < 1e-12
    return saved_events


def macro(events: list[dict]) -> float:
    people = defaultdict(list)
    for event in events:
        people[event["patient"]].append(ap(np.array(event["y"]), np.array(event["logits"])))
    return float(np.mean([np.mean(v) for v in people.values()]))


@torch.no_grad()
def replay(model: torch.nn.Module, data: dict, rows: list[dict]) -> None:
    assert set(data) == {r["recording"] for r in rows}
    for row in rows:
        saved = data[row["recording"]]
        assert saved["patient"] == row["patient"] and saved["names"] == row["names"]
        assert saved["labels"].tolist() == row["onset_target"]
        start = math.ceil(row["onset_seconds"]*256)
        stop = min(start+2560, math.floor(row["offset_seconds"]*256))
        wave = np.load(row["raw_cache"], mmap_mode="r")
        x = torch.tensor(wave[:, start:stop].copy(), device="cuda").unfold(1,256,128)
        ends = start+256+128*np.arange(x.shape[1])
        assert ends[-1] <= stop and saved["support"]["window_end_samples"] == ends.tolist()
        relative = (ends-start)/256
        indices = [np.flatnonzero((relative>lo)&(relative<=hi)).tolist() for lo,hi in [(0,1),(1,3),(3,10)]]
        assert indices == saved["support"]["bins"]
        h = model.contextualize(model.encode(x))[1:].cpu()
        assert h.dtype == torch.float32 and torch.equal(h, saved["learned"])
        spectrum = torch.abs(torch.fft.rfft(x*torch.hann_window(256,device=x.device),dim=-1))**2/256
        parts = [torch.log1p(torch.mean(x*x,dim=-1)),
                 torch.log1p(torch.mean(torch.abs(x[...,1:]-x[...,:-1]),dim=-1)),
                 torch.asinh(torch.mean(x,dim=-1)/50)]
        parts += [torch.log1p(spectrum[...,a:b].sum(-1)) for a,b in [(1,4),(4,8),(8,13),(13,30),(30,80),(80,121)]]
        assert torch.equal(torch.stack(parts,-1).cpu(),saved["physical"])


def main() -> None:
    out, base = study.OUT, study.base
    base.configure()
    protocol = study.read(out/"protocol.json")
    study.assert_hashes(protocol)
    assert not (out/"RUNNING.lock").exists()
    with (out/"VERIFYING.lock").open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        feature_lock = study.read(out/"feature_lock.json")
        assert len(feature_lock) == 10
        for path, sha in feature_lock.items():
            assert study.digest(out/path) == sha
        replay_count, readout_count, ap_count = 0, 0, 0
        aggregate = defaultdict(list)
        for fold in range(5):
            train, val, _ = base.pool_for(fold)
            roles = protocol["folds"][fold]
            assert not set(roles["train"]) & set(roles["validation"]+roles["test"])
            for origin in ("target","mixed"):
                folder = out/f"fold_{fold}"/origin
                data = torch.load(folder/"features.pt",map_location="cpu",weights_only=False)
                if origin == "mixed":
                    target = torch.load(out/f"fold_{fold}/target/features.pt",map_location="cpu",weights_only=False)
                    assert all(torch.equal(v["physical"],target[k]["physical"]) for k,v in data.items())
                model = base.make_model().eval().requires_grad_(False)
                model.load_state_dict(torch.load(base.OUT/f"fold_{fold}/uniform_legacy/{origin}/step_16000.pt",map_location="cuda",weights_only=False)["state"])
                replay(model,data,train+val)
                replay_count += 1
                del model
                torch.cuda.empty_cache()
                for arm in (("A","B","C","D") if origin=="target" else ("C","D")):
                    record = study.read(folder/f"readout_{arm}.json")
                    assert record["protocol_hash"] == study.digest(out/"protocol.json")
                    assert record["numerical_repair_hash"] == study.digest(out/"implementation_repair.json")
                    assert record["feature_hash"] == study.digest(folder/"features.pt")
                    assert record["train_patients"] == sorted(roles["train"])
                    assert record["validation_patients"] == sorted(roles["validation"])
                    candidates = record["selection"]["candidates"]
                    assert [x["C"] for x in candidates] == protocol["C_grid"]
                    expected_groups = [sorted(roles["train"])[i::3] for i in range(3)]
                    for candidate in candidates:
                        accumulated = []
                        assert [s["heldout_patients"] for s in candidate["splits"]] == expected_groups
                        for split in candidate["splits"]:
                            held = set(split["heldout_patients"])
                            assert set(split["training_patients"]) == set(roles["train"])-held
                            fitting = [r for r in train if r["patient"] not in held]
                            scoring = [r for r in train if r["patient"] in held]
                            scaler, clf = refit(data,fitting,arm,candidate["C"])
                            accumulated += verify_events(data,scoring,arm,scaler,clf,split["events"])
                            ap_count += len(scoring)
                        assert abs(macro(accumulated)-candidate["patient_macro_AP"]) < 1e-12
                    best = max(candidates,key=lambda c:c["patient_macro_AP"])["C"]
                    assert best == record["selection"]["C"]
                    scaler, clf = refit(data,train,arm,best)
                    for actual,expected in [(scaler.mean_,record["scaler_mean"]),(scaler.scale_,record["scaler_scale"]),
                                             (clf.coef_,record["coefficient"]),(clf.intercept_,record["intercept"])]:
                        np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=1e-9)
                    result = verify_events(data,val,arm,scaler,clf,record["events"])
                    key = arm if arm in ("A","B") else f"{origin}/{arm}"
                    aggregate[key] += result
                    ap_count += len(result)
                    readout_count += 1
                print(f"Verified fold{fold} {origin}: features and nested readouts",flush=True)
        summary = study.read(out/"summary.json")
        assert summary["protocol_hash"] == study.digest(out/"protocol.json")
        assert summary["numerical_repair_hash"] == study.digest(out/"implementation_repair.json")
        for key, events in aggregate.items():
            assert abs(macro(events)-summary["results"][key]["patient_macro_AP"]) < 1e-12
            people = sorted({e["patient"] for e in events})
            for person in people:
                assert abs(macro([e for e in events if e["patient"]==person])-summary["results"][key]["patient_AP"][person]) < 1e-12
        people = sorted(summary["results"]["A"]["patient_AP"])
        values = {key:np.array([macro([e for e in entries if e["patient"]==p]) for p in people])
                  for key,entries in aggregate.items()}
        deltas = {"B-A":values["B"]-values["A"]}
        for origin in ("target","mixed"):
            c,d = values[f"{origin}/C"],values[f"{origin}/D"]
            for key,delta in {"D-C":d-c,"D-B":d-values["B"],"C-A":c-values["A"],
                              "interaction":(d-c)-(values["B"]-values["A"])}.items():
                deltas[f"{origin}/{key}"] = delta
        for arm in ("C","D"):
            deltas[f"mixed-target/{arm}"] = values[f"mixed/{arm}"]-values[f"target/{arm}"]
        deltas["source_by_pooling"] = deltas["mixed/D-C"]-deltas["target/D-C"]
        assert set(deltas) == set(summary["contrasts"])
        indices = np.random.default_rng(20261109).integers(len(people),size=(20000,len(people)))
        for key,delta in deltas.items():
            reported = summary["contrasts"][key]
            assert abs(reported["delta"]-delta.mean()) < 1e-12
            np.testing.assert_allclose(reported["CI95"],np.percentile(delta[indices].mean(axis=1),[2.5,97.5]),atol=1e-12)
            np.testing.assert_allclose([reported["patient_delta"][p] for p in people],delta,atol=1e-12)
        study.assert_hashes(protocol)
        assert replay_count == 10 and readout_count == 30
        study.write(out/"final_status.json",dict(status="verified_validation_pooling_pilot",time=study.now(),
                    float32_encoder_replays=replay_count, readout_refits=readout_count,
                    inner_readout_refits=readout_count*12, independent_AP_reductions=ap_count,
                    implementation_repair_hash=study.digest(out/"implementation_repair.json"),
                    refit_prediction_atol=1e-9,refit_prediction_rtol=1e-9,AP_tolerance=1e-12,
                    raw_cache_and_historical_hashes_unchanged=True, no_outer_test=True,
                    protocol_hash=study.digest(out/"protocol.json"),summary_hash=study.digest(out/"summary.json")))
        study.write(out/"status.json",dict(status="verified_validation_pooling_pilot",time=study.now()))
    finally:
        (out/"VERIFYING.lock").unlink()


if __name__ == "__main__":
    main()
