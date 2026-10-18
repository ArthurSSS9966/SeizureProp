# Independently optimized seizure experts

The event detector, channel-participation detector and onset-channel classifier
have separate parameters, losses, checkpoint selection and thresholds. These
compact models test task-specific training and waveform encoding. They are not
reproductions of ONCET, CSOPE-Net or a foundation model.

| Expert | Input | Supervision | Output |
| --- | --- | --- | --- |
| Event | Available causal peri-event signal | Ictal versus pre/post-event background | Event score per completed second |
| Participation | Complete ictal signal only | Clinically annotated onset and ten-second channel snapshots, plus positive-only event bags | Participation score per channel and second |
| Onset | Ictal signal from candidate seizure channels only | Onset versus known non-onset participants | Onset score per candidate channel |

All experts support seventeen fixed baseline-relative features. An independently
fitted waveform variant also encodes normalized one-second, 256-sample waveform
patches. The earlier calibration baseline is used for normalization, not appended
to participation or onset inputs. No anatomical labels, coordinates, fixed
channel identities or patient identifiers are model inputs.

## Clinical labels and channel candidates

The external reference annotates channels seizing at onset and at ten seconds
after each clinician's onset. These are two snapshots. They are not full-seizure
membership labels, dense propagation annotations or exact recruitment times.
For completed one-second patches, the onset snapshot is aligned with `[0,1)` and
the ten-second snapshot with `[10,11)`, indices zero and ten. The latter prediction
is available after eleven seconds of signal. Earlier experiments using index
nine retain their historical results; comparisons here re-score old checkpoints
on the same index-ten definition as new models.

A known seizure candidate is positive in either snapshot. Onset positives are
compared with channels negative at onset and positive at ten seconds. Channels
negative at both snapshots have unknown whole-seizure involvement and do not
become onset-training negatives. Events without a known later participant use
positive-only training and are excluded from oracle binary-discrimination
metrics. They remain in operational onset-recall evaluation.

Participation training balances the observed classes separately at each snapshot.
A positive-only multiple-instance term encourages a known participant to be
detected somewhere in the complete seizure. Snapshot negatives are never copied
to other times. Full-event participation accuracy is not identifiable from these
labels.

## Independent fitting and selection

Freeze patient-disjoint training, validation and test roles before processing.
Use only verified spontaneous events. The bounded comparison fits feature and
waveform variants independently for each task, fold and random seed. Every epoch
visits every training patient and their complete seizures; gradients are weighted
equally by patient and by event within patient.

Onset updates include the complete seizure and one prefix sampled uniformly from
predefined feasible observation horizons. This preserves long-event training
while exposing the model to short histories. There is one onset objective, with
no seizure-detection, propagation-ranking or tissue auxiliary loss.

Select each task separately using validation patients only:

- Event: episode F1 selects checkpoint, architecture and threshold/persistence.
- Participation: average patient-macro AP at the two annotated snapshots selects
  checkpoint and architecture; snapshot F1 selects a common threshold.
- Onset: average patient-macro AP over predefined ictal prefixes and the complete
  seizure selects checkpoint and architecture; F1 selects the threshold.

No external pretrained weights are silently imported: any future reuse requires
an audit of training-patient overlap and stimulation provenance.

## Rolling and candidate evaluation

Growing-history evaluation supplies only ictal samples observed by the endpoint.
The last partial second is reported at its actual duration, not as an additional
complete second. A trailing sixteen-second window is an out-of-training-support
robustness diagnostic because training sequences begin at seizure onset.
Report support counts at each horizon; short events cannot contribute to later
horizons. Through eleven seconds, all events in this pilot share support.

Compare onset models on identical clinically known candidate sets first. This is
an oracle diagnostic: the set may include later participants not yet observable.
It must not be described as operational candidate discovery. Then select
candidates with the independently trained participation model's scores available
through the endpoint. Evaluate every true onset channel, including those omitted
by this predicted gate. Predicted-candidate channel evaluation assumes clinical
ictal time boundaries to isolate channel-model capability; it is not a fully
event-gated cascade. Since onset training receives neither predicted activity
scores nor predicted candidate sets, upstream crossfit features are unnecessary
for this experiment.

Event matching requires an alarm in an actual fully ictal frame. Pre-onset
alarms, duplicated alarms and unmatched alarms are counted separately; a release
tail overlapping onset cannot create a true detection. Constant-high output
cannot obtain perfect event F1. Short peri-event background recordings do not
validate continuous-monitoring false-alarm rates.

## Evidence and limits

Preserve prior checkpoints and results. Re-score old checkpoints with the same
labels, candidates, observation support and validation-only calibration; do not
retrain them because of unrelated generic bug fixes. A smaller candidate pool
alone is not model improvement. Differences from prior checkpoints combine
changes in representation, objectives and training, rather than isolating a
single architectural mechanism.

Three seeds measure optimization variability, not additional independent patients.
Patient bootstrap intervals preserve within-patient event dependence. Reused
development folds remain exploratory and require independent confirmation.
Private cohort adapters, raw caches, patient partitions, checkpoints and
individual results remain outside the public package.

Reusable implementation: `models/event_expert.py`, `models/participation_expert.py`,
`models/onset_expert.py`, `training/participation_expert.py` and
`training/onset_expert.py`.

## Methodological context

- [ONCET / DynaSD](https://github.com/wojemann/DynaSD) motivates dilated CNN
  seizure-state detection; its binary ictal output is not an onset-versus-spread
  classifier.
- [AI-Driven Mapping of Seizure Spread Patterns](https://doi.org/10.1002/ana.78203)
  motivates separate channel-state classifiers. Its twenty-second smoothing is
  not adopted for short-latency evaluation.
- [CSOPE-Net](https://doi.org/10.64898/2026.08.14.26360468) motivates learning
  onset morphology with temporal neural representations. Its contrastive
  pretraining, superlet inputs and long peri-ictal window are not implemented in
  this bounded experiment. It is a preprint and targets clinical SOZ.
