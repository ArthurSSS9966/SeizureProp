"""Run the locked random stage, seed training and verification sequentially."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/external_onset_random_seed_20261111"


def write(name: str, payload: dict) -> None:
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_stage(command: list[str], log_name: str, label: str) -> None:
    write("queue_status.json", {"status": label, "time": time.time()})
    with (OUT / log_name).open("a", encoding="utf-8") as stream:
        stream.write(f"\nLaunch {time.time()} {command}\n")
        stream.flush()
        subprocess.run(
            [sys.executable, "-u", *command], cwd=ROOT, stdout=stream,
            stderr=subprocess.STDOUT, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "SUPERVISOR.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started": time.time()}, stream)
    try:
        import run_onset_random_seed_controls as study

        study.checked()
        for name in ("RUNNING.lock", "VERIFYING.lock"):
            assert not (OUT / name).exists(), f"Existing owner lock: {name}"
        if (OUT / "final_status.json").exists():
            final = study.read(OUT / "final_status.json")
            assert final["status"] == "verified_validation_random_seed_pilot"
            assert final["protocol_hash"] == study.digest(OUT / "protocol.json")
            assert final["summary_hash"] == study.digest(OUT / "summary.json")
            for relative, expected in final["artifact_hashes"].items():
                assert study.digest(OUT / relative) == expected, relative
            study.assert_random_verified()
            write("queue_status.json", final)
            return
        if not (OUT / "random_final_status.json").exists():
            run_stage(["tools/run_onset_random_seed_controls.py", "--stage", "random"],
                      "training.log", "random_readouts")
            run_stage(["tools/verify_onset_random_seed_controls.py", "--stage", "random"],
                      "verification.log", "random_verification")
        random_receipt = study.read(OUT / "random_final_status.json")
        assert random_receipt["status"] == "verified_validation_random_control_stage"
        study.assert_random_verified()
        run_stage(["tools/run_onset_random_seed_controls.py", "--stage", "train"],
                  "training.log", "seed_training")
        run_stage(["tools/run_onset_random_seed_controls.py", "--stage", "readouts"],
                  "training.log", "trained_readouts")
        run_stage(["tools/verify_onset_random_seed_controls.py", "--stage", "final"],
                  "verification.log", "final_verification")
        final = study.read(OUT / "final_status.json")
        assert final["status"] == "verified_validation_random_seed_pilot"
        assert final["protocol_hash"] == study.digest(OUT / "protocol.json")
        assert final["summary_hash"] == study.digest(OUT / "summary.json")
        for relative, expected in final["artifact_hashes"].items():
            assert study.digest(OUT / relative) == expected, relative
        write("queue_status.json", final)
    except Exception as error:
        failure = {"time": time.time(), "error": repr(error), "traceback": traceback.format_exc()}
        write("supervisor_failure.json", failure)
        write("status.json", {"status": "action_required", **failure})
        raise
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid():
            lock.unlink()


if __name__ == "__main__":
    main()
