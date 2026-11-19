# Repository maintenance boundaries

The supported application interface is `python -m seizureprop`. Research
experiments have separate, frozen protocols. A newer experiment does not replace
an older result or make its implementation disposable.

| Area | Role | Maintenance policy |
| --- | --- | --- |
| `src/seizureprop/{data,features,models,training,evaluation,workflows}` | Installed package and research components | Check imports, registry/config callers, tests, checkpoint class names and historical protocol hashes before editing. Package membership alone does not mean currently recommended. |
| `tools/run_*`, `tools/verify_*`, `tools/supervise_*`, launchers | Local study entry points and verification chains | Preserve completed protocol implementations. Start new scientific work under a separate protocol, never silently rewrite old runners. |
| `scripts/` | Earlier cohort-specific drivers and compatibility wrappers | Several current tools still import these. Keep until callers are explicitly migrated and results verified. |
| `src/seizureprop/legacy/` | Old waveform code, notebook and pickle compatibility | Retain original module aliases and artifact semantics. |
| `legacy/third_party/s4/src/` and `extensions/` | Archived general sequence framework | Not installed. One canonical model tree is retained, with original licenses. General audio/image/language benchmarks are not endorsed seizure workflows. |
| `result/`, `data/`, `checkpoints/`, local configs and reports | Scientific evidence and private inputs | Never classify as disposable from naming, age or low AP. |

## Entry points for current work

- Package/application contracts: `src/seizureprop/README.md`, `cli.py`, `config.py`
  and `workflows/experiment.py`.
- Scientific inventory: `tools/audit_repository.py`. It scans tools as well as
  package code and reports ambiguous import resolution. It imports no study code
  and cannot establish that an unreferenced file is dead.
- Latest completed onset architecture study: local
  `tools/run_external_onset_architecture.py` and its separately locked protocol.
  It remains a historical reference, not an automatic next experiment.
- Trusted historical notebook setup: `seizureprop.notebooks.initialize`.

## Safe cleanup

Take hashes before changes and inspect live process ownership. Inspect Git status
without staging unrelated edits. Remove exact redundant sources only after
validating all retained copies and saving a recovery manifest. Keep every removed
upstream license available in the retained tree. Verify old content receipts via
explicit path mappings rather than editing historical manifests.

For future extraction of shared runner code, first build a new implementation
with contract tests and compare it to the frozen implementation. Do not redirect
old verified experiments to changed behavior. A compatibility wrapper can still
be useful when the implementation it preserves is no longer a research priority.

## Scope of the November 2026 cleanup

Removed 82 exact duplicate S4 archive files, including 76 Python files and 20,208
Python source lines. Retained the canonical copies and attribution. Repaired the
static inventory's omission of `tools/` and installed/direct-script import aliases.
Historical neural models, protocols, data, predictions and source exclusions were
not simplified based on their measured performance. Detailed receipts are local
under `result/repository_reset_20261108/`.
