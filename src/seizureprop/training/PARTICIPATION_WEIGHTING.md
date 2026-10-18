# Sparse participation weighting

`weighted_sparse_ictal_loss` adds two independent training controls to the existing
participation objective. It does not change the encoder, inference inputs or labels.

- Hardness weights in [1, 2] redistribute observed snapshot BCE within each class.
  Derive strata from training patients only, without mining held-out errors.
- Confidence in [0, 1] reduces contributions from uncertain annotations. Its
  denominator remains the hardness-only class weight, so common timing uncertainty
  does not cancel. Targets stay binary and are not replaced by vote fractions.
- The positive-only whole-event max-MIL term and equal outer term weights remain
  unchanged. Confidence therefore changes the relative snapshot/bag contribution;
  this is an explicit experimental factor.

Only observed onset and ten-second snapshots receive negative supervision. No
negative snapshot is copied to other ictal frames. All-one weights recover the
original loss exactly. Clinical confidence and signal strata are optimization
heuristics, not proof of biological involvement or artifact.

Keep waveform preprocessing, patient partitions, model initialization and search
budgets matched. Choose checkpoints and thresholds on validation patients only;
evaluate all contacts and report missed onset channels after candidate filtering.
Reused development cohorts do not constitute independent confirmation.
