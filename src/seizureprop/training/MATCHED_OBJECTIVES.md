# Matched ictal and onset objectives

The target-only ablation uses `MatchedTemporalMap` for both separately fitted
models. Its parameters are identical to `DirectOnsetModel`: a waveform CNN,
cross-channel attention, causal temporal convolutions, prefix pooling and an
MLP. Every column of its channel-by-time output equals the direct head evaluated
on the prefix ending at that column. No anatomy, channel identity, clinical
candidate restriction or fixed channel ordering enters either model.

## What is held constant

Both arms use the same patient-disjoint training/validation/test partitions,
raw waveform caches, available channels, input clips, normalization, encoder
initialization, head initialization, minibatch order, optimizer, epoch counts,
plain BCE and checkpoint criterion. There is no objective-specific early
stopping or class reweighting. All channels contribute to training and testing.

Each event provides an initial ictal clip and equal-duration nonictal clips
ending ten seconds before onset and starting ten seconds after offset. The
ictal clip has weight 0.5 and the two negative clips each have weight 0.25;
events within a patient and patients are weighted equally. Both arms receive
exactly these clips. Evaluation supplies only the ictal clip. Negative training
examples are necessary: an ictal classifier trained only on ictal inputs would
have no negative class.

The **only training variation is the target matrix**:

- Ictal objective: the event-time ictal label is repeated across every channel.
- Onset objective: the clinical onset-membership vector is repeated across the
  ictal clip. All other channels are negative.
- Both objectives: the nonictal clips have all-zero targets.

These are distinct meanings of the output matrix. The first is a weakly labeled
ictal score; the second is an evolving estimate of onset membership. Neither is
a dense, ground-truth-supervised recruitment map.

## Selection and endpoints

The primary readout is the final observed-prefix output for both models.
Both checkpoint selections maximize patient-macro all-channel onset AP on
validation patients. Thus the ictal arm uses clinical onset labels for model
selection, although its gradient updates use event-time labels only. This is
deliberately symmetrical and must be disclosed when interpreting the ablation.
Fixed-final-epoch checkpoints are also retained.

Secondary mean, peak and sustained-crossing readouts apply identically to both
arms. Crossing threshold and persistence are selected on validation patients
separately at each observation duration; full-seizure settings are not reused
for short prefixes. The primary duration is ten seconds; other prespecified
durations are sensitivity analyses. Seizures shorter than a duration are capped
at their real offset without adding postictal data. Report actual exposure.

AP ranks every supplied channel against binary clinical onset labels. It does
not require a clinical ranking or a fixed classification cutoff. Undetected
channels remain in the denominator with tied scores. Clinical event start is
provided; this is not automatic event detection. Paired patient intervals and
all prespecified readouts must remain visible, including reversals or null
effects. Reusing development folds is exploratory, not independent confirmation.

Checkpoint reproducibility and numeric-precision sensitivity are separate checks.
Replay saved predictions with the original device, autocast dtype and encoder
chunk size. Compare CPU and GPU outputs at the same float32 precision, with
TF32 disabled for that comparison. Measure bfloat16-versus-float32 metric changes
on fixed checkpoints without reselection or retraining. Preserve any original
cross-precision verification failure rather than increasing its tolerance until
it passes.

## LiNDDA source fidelity and observation limits

Sources: [paper](https://www.medrxiv.org/content/10.64898/2026.02.15.26346325v1.full),
[official code](https://github.com/wojemann/DynaSD/tree/48b2b959605a37fb03a4d99ae6fcc1459c04cc37),
[submission tag](https://github.com/wojemann/DynaSD/tree/897c3d5d0b7dbc36799f65dc78e991df1bf75788).

The paper and code differ. The text specifies zero-intercept VAR, mean absolute
prediction error, a 1–120 Hz bandpass and 20 score samples of smoothing. The
pinned official closed-form implementation includes an intercept, returns raw
window RMSE, and its preprocessing helper uses 3–150 Hz. Its default ten-second
smoothing converts to 19 overlapping score windows. Keep code-based and
text-based recipes separate; never choose between them using test performance.

LiNDDA includes baseline scaling and dynamics fitting, bipolar signals, notch
and bandpass filters, resampling, AR(1) prewhitening, error scoring, smoothing,
thresholding and k-of-n sustained detection. A threshold-free onset margin
can also be derived from the kth-largest smoothed error in a forward activity
span. It is the threshold at which a first-second onset detection appears,
allowing a continuous all-channel AP rather than AP of binary predictions.

For a time-budgeted comparison, truncate raw data **before** noncausal
preprocessing and smoothing. Refilter separately at each budget; filtering an
entire seizure and cropping afterwards would use future data. Centered
smoothing and forward activity windows may assign earlier retrospective onset
times, so these timestamps are not causal detection latency.

Original-paper reproduction is conditional on source availability. Missing
baseline intervals, different cohorts, unavailable original masks and
paper/code discrepancies must be recorded explicitly. An available-data
adaptation with a fully implemented pipeline must not be called an exact
replication of published performance. Do not silently relax sustained detection
when the observation is too short; retain channels and report insufficient
duration.
