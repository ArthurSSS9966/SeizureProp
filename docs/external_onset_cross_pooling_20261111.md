# Crossed physical and frozen SSL pooling controls

Authorized November11,2026 as the next development comparison. The completed
November9 study simultaneously changed physical and learned pooling in its C-D
contrast. Its AP difference cannot identify which modality's summary caused it.
This study fills the two missing cells without changing the encoders or readout.

| Arm | Physical summary | Learned summary | Execution |
| --- | --- | --- | --- |
| C | first/last/mean | first/last/mean | immutable parent readout |
| D | early/middle/late means | early/middle/late means | immutable parent readout |
| E | early/middle/late means | first/last/mean | new primary candidate |
| F | first/last/mean | early/middle/late means | new attribution control |

Retain both uniform-legacy target16000 and mixed16000 recipes, seed17, five
original patient folds. Target means external MultiExpert, never USC. Additional
source SSL used only the permitted ds004100 training waveforms without clinical
contact labels. No source roles or signal transforms change. Ten verified cached
per-window feature dictionaries are reused, without encoder extraction or replay.
Twenty new final linear readouts and240 inner fits are required. Thirty parent
A/B/C/D readouts are included by immutable hashes, without refitting or rescoring
their channels. Aggregate their existing logits/AP only to verify reductions.

All vectors retain384 learned columns,27 physical columns and three availability
flags. Reuse the exact cached window support, clinical timing, bin boundaries and
empty-bin padding. Later learned embeddings retain causal prefix information;
this is not a comparison of temporal modeling against a timeless representation.

Readout: weighted StandardScaler and balanced L2 logistic regression, lbfgs,
tol1e-8, max_iter5000, random_state20261024, one numerical thread for scaling and
fitting. Preserve inverse training-patient channel-sample weights. C grid is
0.01/0.1/1/10, selected through the original three sorted round-robin training
patient groups, pooled inner patient-macro AP, smallest C on exact ties. Original
validation patients do not select C, source recipe, feature summary or checkpoint.
Each arm independently selects C inside training patients, so contrasts concern
summary/readout pipelines rather than holding the fitted coefficients fixed.

The primary contrast is mixed E-C, proposed after observing previous development
results. Also report target E-C, both sources' F-C, D-E, D-F, E-B and interaction
D-E-F+C; report mixed-target E and F. All-channel event-specific onset AP uses
the supplied clinical start and original offset-truncated up-to10s horizon.
Average event-fold instances within patient, then across patients. Use paired
patient bootstrap with20000 shared resamples, seed20261111, percentile95%
intervals; report all patient changes. Overlapping folds and repeated development
limit inference; no multiplicity-adjusted confirmation claim. Do not select
patients, bins or source mixtures from the new results.

Preserve one-seed and post-hoc recipe limitations. A positive physical-only bin
effect does not imply an incremental benefit when fused with learned features.
No random-encoder control, extra seed, finetuning, new SSL, calibration, outer-test
scoring, clinical relabeling or additional study is authorized by this protocol.

Before fitting, lock code, parent receipts, all ten caches, thirty parent readouts
and98 historical receipt hashes. Run synthetic crossed-column and empty-bin
tests. A separate verifier reconstructs E/F vectors, checks row/label/role/support
provenance, independently refits240 inner and20 final models at1e-9 tolerance,
reduces AP independently at1e-12, and checks patient/bootstrap results and
unchanged hashes. No tolerance repair is planned. Only the matching final
summary receipt with verified_validation_cross_pooling_pilot establishes completion.
