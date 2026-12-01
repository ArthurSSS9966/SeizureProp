# Independent baseline-token channel models

`TokenParticipationExpert` and `TokenOnsetExpert` instantiate the same compact
channel-token encoder design with separate fitted parameters. They are an sEEG
adaptation inspired by the calibration principle in
[SPINT](https://arxiv.org/abs/2507.08402), not an implementation of the published
spike-decoding model or a validated foundation model.

## Input and output

Both models receive ictal features `[channels, observed_frames, 17]` and an
explicit earlier nonictal calibration tensor `[channels, baseline_frames, 17]`.
The caller must select baseline from times preceding the event. Calibration
frames never enter the ictal temporal sequence. Patient or channel identifiers,
coordinates, G/W labels and the other model's predictions are not inputs.

A shared feature mapping pools each calibration channel's mean and variation
into an identity vector. The encoder adds that vector to causal temporal signal
features, then exchanges information through latent population attention. This
learns residual signal context, not a guaranteed anatomical identity. Existing
baseline normalization removes some amplitude cues.

- Participation returns independent channel-by-frame logits `[channels, frames]`.
- Onset returns one logit per supplied candidate channel `[channels]`, using
  early, final, mean and attention-weighted temporal summaries.

Use sigmoid scores for independent binary targets. There is no channel-wise
softmax restriction that only one channel can participate or initiate an event.
Scores require separate calibration before clinical confidence claims.

## Training and matched control

Each task owns its encoder, loss, optimizer, checkpoint selection and validation
threshold. The participation objective uses only available annotated snapshots
and positive event bags. Unannotated ictal frames are not negative examples.
The onset objective compares annotated onset with known later participants;
complete ictal input and predefined observed prefixes can be trained together.

`use_identity=False` retains the same architecture and initialization draws but
disables the calibration contribution. Compare that control with
`use_identity=True` on fixed patient-disjoint roles. This separates the identity
contribution from a broader architecture change. A result from the combined
participation/onset pipeline changes both models and cannot identify either
model's individual contribution by itself.

Keep clinical candidate evaluation separate from predicted-candidate evaluation.
Both use held-out patients; clinical candidates are a diagnostic oracle, not a
validation split. Include true onset channels removed by a predicted gate in the
final evaluation. Report all-channel AP and explicitly labeled gate-aware AP
separately where hard exclusion limits attainable recall.

Model invariants are checked in `tests/test_channel_token_experts.py`. Fitted
weights, patient partitions, cohort drivers and individual predictions remain
private experiment artifacts.
