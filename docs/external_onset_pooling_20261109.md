# Temporal pooling and frozen SSL development factorial

Authorized November 9, 2026. This separately locked comparison uses existing
external MultiExpert development folds only. No USC inputs, new SSL optimization,
outer-test scoring, patient calibration, anatomical filtering or relabeling.

## Question and controls

A: nine physical features per window, first/last/mean summary.
B: identical physical features, early/middle/late means.
C: A plus frozen uniform-legacy learned features, first/last/mean summary.
D: B plus the same learned features, early/middle/late means.

Use both original target16000 and mixed16000 checkpoints at seed17, five folds.
These are ten immutable encoders from the verified source-exposure study. The
choice of uniform-legacy was motivated by earlier development results and is
post-hoc. Neither source recipe is selected from the present scores. Physical A/B
are identical across source recipes and fitted once per fold: 30 final readouts.

## Signal support and matching

Reuse causal bipolar microvolt caches and the original zero-calibration input.
Sample start is ceil(clinical onset * 256); stop is min(floor(offset * 256),
start + 2560). One-second windows have a half-second hop; incomplete last windows
are discarded exactly as in the historical reference. Bins assign window END
times relative to that sample-aligned start: (0,1], (1,3], (3,10]. The first window
therefore belongs to the early bin. Store actual sample supports and the at-most
one-sample onset rounding offset. This avoids accidentally emptying the early
bin when the clinical timestamp is between samples. Temporal embeddings remain
causal prefixes, so a later embedding can contain preceding information.

An absent bin receives a zero vector. Every arm receives the same three bin
presence indicators; no event is dropped for being shorter than ten seconds.
Physical dimension is 27+3; combined dimension is 384+27+3. The features remain
the original RMS-related log-power, line-length-related log-difference, signed
mean and six fixed-unit log-spectral bands. No new normalization is fitted to
patients. The decoder scaler is fitted only on its training partition.

## Readout selection and endpoint

Identical L2 logistic readouts, balanced class weights, sample weights inverse to
the total channel samples of each training patient, then normalized to sample
count. StandardScaler uses these same weights. Solver lbfgs, max_iter 5000;
nonconvergence is a failure, not a reason to silently change the protocol.

Prespecified C grid: 0.01, 0.1, 1, 10. Three inner folds use sorted training patient
IDs distributed round-robin. Fit scalers and readouts using inner training patients
only. Select maximum pooled inner patient-macro AP; exact ties favor smaller C.
The frozen encoder had seen inner holdout waveforms during the original SSL:
inner CV evaluates readout label generalization, not an independently retrained
representation pipeline. Original fold validation patients were excluded from
that encoder's training. No development validation label selects C or checkpoints.

Fit the selected readout on all original fold training patients. Score all original
validation channels against event-specific onset membership, supplied clinical
start, up-to-ten-second horizon. Preserve original event-fold-instance reduction:
mean event AP within patient, then equal-weight mean across patients. This is
retrospective onset-contact ranking with known seizure timing, not seizure detection.

Primary B-A; secondary D-C, D-B, C-A and (D-C)-(B-A), for both frozen source recipes.
Also report mixed-target at each pooling method and its interaction. Descriptive
paired patient bootstrap: 20,000 resamples, seed20261109, percentile95% intervals.
Shared indices across contrasts; overlapping folds and multiplicity limit inference.
An absolute 0.02 AP gain is a resource-prioritization threshold, not a clinical one.
No automatic follow-on training is authorized. One SSL seed leaves seed variability
unknown. Current patients have been reused for development; no fresh confirmation.

## Integrity and acceptance

Lock protocol, code dependency hashes, ten checkpoint hashes, existing manifests
and historical receipts before extraction and scoring. Hash raw caches. Lock ten
feature files before any readout. Save all inner split memberships, candidate
scores, scaler parameters, coefficients and per-channel logits. Independent verifier
replays every new encoder feature set in original float32 on GPU, reconstructs
physical features and window supports, refits all 360 inner and 30 final readouts,
independently reduces tied-score AP and patient means, and checks historical hashes.
Historical optimization, clinical scoring and old GPU verification are not rerun.
Only a matching final summary hash with verified_validation_pooling_pilot counts
as completion. Interrupted completed stages are reused after receipt checks.
