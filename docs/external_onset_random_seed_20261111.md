# Matched random encoders and independent SSL seeds

Authorized November 11, 2026 after the research synthesis. This is a new,
separately locked development study, not an extension of an old training budget.
The current task is event-specific onset ranking from external sEEG with a
supplied clinical start. No USC input, old experiment rerun, clinical relabeling,
outer-test scoring, patient adaptation, new architecture or publication occurs.

## Fixed questions and study cells

The primary question is whether the uniform-legacy trained encoder improves
mixed-source C onset AP over a matched untrained encoder. A second question is
whether that effect and the C/E comparison persist across independent SSL seeds.
Fresh-patient availability is audited separately; it is not claimed from these
reused development patients.

Use the five original folds, source recipes target and mixed, and encoder seeds
17, 29 and 43. Preserve the current C reference (physical global plus learned
global) and E candidate (physical bins plus learned global). Global means
first/last/mean; bins and availability flags are exactly the November9/11
sample-aligned definitions. Preserve 414 feature columns and all channels.

- Reuse seed17 trained C/E predictions from the verified pooling/cross-pooling
  studies by immutable hashes: 20 readouts. Do not optimize or replay their
  trained encoders, refit their readouts or change their predictions.
- Train seeds29/43, five folds, target/mixed: 20 new uniform-legacy trajectories,
  each fixed at 16,000 updates. Only the final budget-fixed snapshot is used for
  the new onset readouts. No validation-dependent encoder checkpoint selection.
- Extract untrained representations for seeds17/29/43 in all five folds: 15
  random encoder caches. The corresponding model initialization exactly matches
  the trained encoder recipe and seed, before any update. Historical random
  caches are differently pooled and are not used as a substitute.
- Fit C and E for every new representation: 40 trained and 30 random final
  readouts, with 840 inner fits. Reuse the ten physical-only A/B parent readouts.

Random encoders have the same architecture and downstream supervised fitting;
they receive no SSL gradient. The comparison isolates the added effect of the
fixed pretraining procedure under this readout, not every possible form of SSL.

## Data, training and selection

Target is external MultiExpert, never USC. Retain the locked 22-patient/44-event
natural cohort, original patient roles, causal bipolar microvolt raw caches and
all source exclusions. Additional source waveforms are exactly 85 ds004100 ictal
records from the permitted 21 disjoint training patients. No source contact
labels pass the SSL input whitelist. Validation/test patients never optimize
that fold's encoder or readout.

Target16k uses 16,000 target updates; mixed16k alternates 8,000 target and 8,000
source updates. Match target sample streams within each seed/fold and retain the
common 16,000-step learning-rate schedule. This is equal-total-update source
substitution, not equal target exposure. Preserve two microbatches/update,
AdamW, 1e-4 to 1e-5 cosine learning rate, weight decay 0.01 and gradient clip 1.
Seed changes affect initialization, global RNG and sampler streams as explicitly
recorded in the protocol. Model/data-role changes are not bundled with seeds.

Save optimizer, model, global RNG and sampler RNG every 250 updates. Resuming
must restore all of these; completed stages are reused by hash. Fixed pretext
diagnostics are descriptive and do not select budgets. Falling late loss leaves
convergence unresolved; no automatic budget increase is authorized.

Onset readouts retain one-second windows, half-second hops, original clinical
offset truncation and up-to-ten-second horizon; no baseline support or patient
adapter. Use the verified weighted scaler and balanced logistic regression:
lbfgs, tol1e-8, max_iter5000, random_state20261024, one numerical thread for
scaling/fitting. Select C from 0.01/0.1/1/10 in the original three sorted
round-robin training-patient groups; maximize inner patient-macro AP, smallest C
on exact ties. The frozen encoder saw those inner-heldout waveforms in SSL but
not their onset labels in the readout fit. Original validation labels never
select C. Do not select a favorable encoder seed.

## Prespecified reporting and uncertainty

Primary full contrast: mixed C minus matched random C, pairing the same encoder
seed and fold. Compute each seed's patient AP first, then average paired
differences across seeds within patient. Bootstrap patients with 20,000 shared
draws, seed20261111, percentile 95% intervals. Do not treat 36 seed-patient
combinations or overlapping event-fold instances as independent patients.

Report C and E for target, mixed and random at every seed; seed-mean AP and
sample standard deviation across the three seed-level macro AP values; all
patient differences. Secondary comparisons include E trained-minus-random,
target trained-minus-random, E-C within source, mixed-target, and matched
physical-only references. Report each paired contrast at every seed and its
sample standard deviation so averaging does not conceal a reversal. Patient
bootstrap intervals are conditional on these three seeds; they do not estimate
joint uncertainty over unseen patients and unseen training seeds. No
multiplicity-adjusted confirmation is claimed.

The random-stage interim contrast pairs trained seed17 only with random seed17.
Random seeds29/43 describe initialization variability until their corresponding
trained models finish; they are not substituted into matched seed17 contrasts.
No interim result changes or cancels the prespecified seed-training cells.

All clinical outputs use the 12 original validation patients, 23 unique events
and 26 event-fold instances. These patients have been repeatedly inspected.
Three seeds estimate a limited form of training variability, not fresh clinical
confirmation. AP is a ranking metric, not calibrated confidence, propagation,
clinical EZ or patient-adapter efficacy.

## Stages, verification and preservation

Before first clinical scoring, lock new code, configuration, manifests, parent
receipts/readouts, historical code and raw-cache hashes. New training-only tests
must cover matched plans, feature dimensions/support, frozen parameter scopes,
and deterministic optimizer/RNG resume without using validation onset outcomes.
Historical implementation checks are preserved rather than rerun.

Execute sequentially:

1. Build 15 random feature caches and 30 nested-selected C/E readouts.
2. Independently replay all 15 original-float32 GPU feature extractions, refit
   30 final and 360 inner models, and verify independent AP/patient reductions.
   Require random_final_status.json status verified_validation_random_control_stage.
3. Train the 20 new SSL trajectories. Before new trained onset readouts, create
   a 45-entry representation lock covering their 20 final snapshots, ten reused
   seed17 snapshots and 15 random initial states. Fit the 40 trained C/E readouts.
4. Independently replay 20 new original-float32 trained feature caches, refit
   40 final and 480 inner models, and check source exposure, seed summaries,
   scalers, logits, AP, paired intervals and unchanged historical hashes.
   Reuse the verified random stage by hashes, without replaying it again.

Cumulative verification covers 35 new encoder caches, 70 final and 840 inner
fits. Strict refit tolerance remains 1e-9 and AP tolerance 1e-12. Completion
requires final_status.json status verified_validation_random_seed_pilot with
the current summary hash. The random stage is an interim result, not completion
of seed confirmation. No completed historical encoder or optimizer is replayed.

The hidden supervisor runs one stage at a time with append-only logs. A failed
process query is not evidence that workers stopped. Before authorized recovery,
prove no matching runner, verifier, supervisor or wrapper is alive; remove only
confirmed stale owner locks. Preserve unrelated GPU jobs. Keep the user's
20-hour monitoring interval, and retire monitoring after final verified delivery.

## Fresh-patient feasibility work

Audit public/local external sources for event-specific onset contacts, compatible
signal/annotation units, prior patient exposure, access/license and acquisition
requirements. Patient-level SOZ, stimulation-induced events and ten-second
involvement cannot silently replace the natural event-onset target. Previously
used outer patients do not become fresh after renaming a split. Do not score a
candidate cohort without its own eligibility and evaluation protocol. If no
compatible accessible unseen cohort is available, report the concrete data or
access gap instead of claiming independent confirmation. No outreach, protected
data acquisition or clinical scoring is included in this metadata audit.
