# Numerical convergence addendum

The original protocol, runner and verifier bytes are preserved. The first run's
30 readouts and summary are archived as unverified; they are not reportable results.

Independent refits exposed cross-process logistic optimization sensitivity with
the default stopping tolerance 1e-4. The first discrepancy was 2.84e-6 in logits;
another reached 0.0589. Independently constructed matrices were exactly equal.
The original fitting function reproduced the same discrepancy. A provisional
verification-only tolerance change was rejected because it failed on the larger
discrepancy; its code, receipt and failure logs are preserved. We do not accept
the initial results by loosening verification thresholds.

The corrected execution fixes BLAS/OpenMP to one thread across weighted scaler
fitting and logistic fitting and tightens solver tolerance to 1e-8. Solver type,
5000 iteration ceiling, objective, C grid, inner patient splits, weights, frozen
features, endpoint, bootstrap and all four arms are unchanged. A training-only
preflight on the affected high-dimensional configuration converged in 418
iterations and reproduced coefficients exactly across two processes. This check
does not establish the full experiment's reproducibility; the independent verifier
must still pass all 360 inner and 30 final fits at original strict tolerances.

The numerical convergence change is explicit in implementation_repair.json,
which pins original/corrected code hashes and the unchanged protocol hash. New
readouts and the final receipt bind its hash. All 10 existing feature caches are
reused. No new SSL optimization, historical scoring, raw-data transformation or
scientific search choice is introduced. All readouts are refitted under the same
correction, regardless of their earlier scores. The source recipe and pooling
effects will be interpreted only after verification, with development limitations.
