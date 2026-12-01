# Full-channel ictal-map comparison

This experiment asks whether recognizing an ictal recording interval is
sufficient to rank clinically annotated onset channels. It does not assume that
an independent onset model must win.

## Inputs and targets

Use every eligible channel from every natural seizure assigned to training.
Split patients before preparation; all recordings, channels and overlapping
windows from one patient inherit the same role. Inner validation selects fitted
checkpoints and downstream readout settings. Outer test labels only score the
locked comparison. Reused exploratory patients are not an independent validation
cohort.

The waveform grid uses 256 Hz bipolar signals, one-second windows and a
half-second hop. Causal filtering and a reserved earlier baseline normalization
are shared by every arm. Exclude boundary-straddling windows and acquisition
padding. Event-detection metrics start after baseline calibration finishes.

Following the historical USC classifier, every channel's window wholly inside
the clinical seizure interval receives label 1; windows wholly outside receive
label 0. These are **event-time weak labels**, not verified local ictal-channel
labels. Pre/post-event negatives are peri-event controls, not adjudicated
all-day interictal monitoring. Onset and ten-second contact lists never select
input channels or define the map models' training targets.

## Separately fitted models

| Arm | Input and output | Supervision |
|---|---|---|
| Single-channel ictal map | Independent waveform window to one logit; stack into channel × time map | Event-time ictal/nonictal |
| Multichannel ictal map | Same waveform encoder plus channel attention; channel × time logits | Same event-time target |
| Direct onset comparator | Observed ictal waveform sequence to one logit for every channel | Clinical onset membership across all channels |
| Linear NDD comparator | Baseline-fitted multivariate forecasting error per channel/window | Unlabelled baseline dynamics |

The CNN preserves morphology and explicit log-amplitude/line-length summaries.
Channel attention is permutation equivariant: neighboring matrix rows do not
imply neighboring anatomical locations. The multichannel arm warms up its head
on frozen single-channel embeddings, then fine-tunes the full model. The
controlled direct-onset comparison freezes the same ictal-trained encoder and
fits a temporal/channel head. Its failure would not rule out a better
onset-specific encoder.

The early-onset extension trains separate all-channel models on fixed initial
ictal observations of 2, 5, 10, 20 and 30 seconds, with shorter events capped at
their available duration. Each model warms up its onset head and then fine-tunes
its waveform encoder. Validation patients select checkpoints and the observation
duration before test scoring; all prespecified test durations remain visible.
This extension is distinct from the full-sequence controlled readout above.

The two available annotation times support four operational groups: positive at
both, onset only, ten seconds only, or neither. The last group is negative at the
two snapshots, not verified negative throughout the event. Current-window
activity and cumulative recruitment are different outputs: an onset-only channel
has already participated even if it is absent from the ten-second activity list.
Only current activity can be compared directly against that list. Sparse
snapshots cannot validate all intermediate recruitment times or their ordering.

`models.ictal_map` exposes these neural models directly; they are experimental
interfaces and are not automatically exported by the existing app predictor.
Sigmoid scores are not calibrated probabilities.

## Matched evaluation

Evaluate onset AP, AUROC and tie-aware Acc@N against the same binary clinical
onset membership vector over **all usable channels**, without a clinical
candidate pool or tissue filter. AP requires binary membership labels, not an
annotated temporal ordering.

Compare accumulated probability, peak probability and first sustained threshold
crossing. Select crossing settings using validation patients only. Report all
prespecified observation horizons; never select the best test duration. Clinical
event start is supplied to every method, making this a localization benchmark
rather than end-to-end event detection.

`evaluation.linear_ndd.LinearNDD` independently reproduces the closed-form
[LiNDDA implementation](https://github.com/wojemann/DynaSD/tree/48b2b959605a37fb03a4d99ae6fcc1459c04cc37).
It learns baseline dynamics without onset labels and is not the nonlinear NDD
model. Common preprocessing, a common available baseline and omission of the
original future-dependent smoothing are explicit adaptations. Compare first
window, mean/maximum deviation and validation-selected sustained crossings;
do not represent a matched adaptation as the published protocol or score.

A strong event classifier with weaker onset retrieval shows a limitation of
this training objective/readout. Shared event labels can encourage a 2D model
to broadcast a global ictal state to all channels. Neither outcome establishes
true neuronal recruitment, directed propagation or a universal failure of
probability maps. This small peri-event cohort does not establish foundation
model capability.
