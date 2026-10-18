# Participation loss and network-feature controls

The participation model predicts one sigmoid score per channel and completed
one-second frame. Multiple channels may be positive. Its objective is separate
from event detection, onset classification, tissue classification and propagation
ranking.

`models/participation_network.py` retains the original causal signal backbone.
Optional residual fusion accepts eighteen bounded network descriptors plus a
binary availability flag. Channel context can be a symmetric mean or attention
over channels at the same time. Attention never treats future frames as context.
The original backbone is initialized before additional parameters; the mean
model without network input delegates to the original implementation.

## Signal-derived connectivity

`features/phase_connectivity.py` accepts unclipped bipolar ictal voltage sampled
at 256 Hz. Each completed five-second trailing window contains nine overlapping
one-second, mean-detrended Hann segments. Cross-spectra are averaged across
segments before normalization. Imaginary-coherence features use the absolute
imaginary part of coherency. The ordinary-coherence control uses magnitude-squared
coherence. Both summarize eligible neighbors by mean, 90th percentile and
population standard deviation in six bands: 1–3, 4–7, 8–12, 13–30, 31–80 and
81–120 Hz.

Self-connections and bipolar pairs sharing a contact are excluded. The first
four completed frames, an incomplete final frame and unsupported spectra have
zero features with availability zero. No future or preictal samples are padded
into a connectivity window. Earlier data may initialize a causal preprocessing
filter, but are not appended to the participation input. Nonlinear voltage
clipping must not precede connectivity estimation. Neither estimator requires
anatomical labels, coordinates or patient embeddings. Imaginary coherence is
undirected statistical dependence, not proof of a causal propagation route.

## Sparse clinical supervision

`training/participation_network.py` offers three controlled objectives:

- `baseline`: the existing class-balanced BCE at observed onset and ten-second
  snapshots, plus positive-only whole-event max-pool supervision.
- `snapshot_only`: remove the positive bag term. This diagnostic does not provide
  supervised gradients for unknown later frames, even when a full sequence is
  passed to the model.
- `focal`: apply the focal factor to observed snapshot BCE while retaining the
  original positive bag term. A zero focal exponent exactly recovers baseline.

Unknown labels are masked before loss computation. Snapshot negatives never
become whole-seizure negatives. Focal weighting also changes snapshot gradient
scale relative to the unchanged bag term; its effect is not a pure architecture
comparison.

## Evaluation boundaries

Freeze patient roles before feature extraction or fitted normalization. Select
models, checkpoints and thresholds using validation patients only. Compare
correctly assigned network features with a label-independent node-permuted
control, keeping each permutation fixed across time. Separate the effects of
loss, channel context and network inputs before examining combinations.

Report labeled-snapshot AP/F1 separately from candidate-pool and downstream onset
metrics. An onset/ten-second clinical pool does not label all channels that may
participate later. Accumulating activity over the entire seizure can therefore
produce a larger pool without establishing that every extra channel is a false
participation prediction. Recompute onset scores when candidates change because
the onset model's channel context also changes. Keep gate-dropped true onset
channels in the denominator. A channel experiment supplied with clinical event
boundaries does not validate a complete automatic detection/localization cascade.

Scientific invariants are exercised by `test_phase_connectivity.py` and
`test_participation_network.py`, including independent Welch/CSD agreement,
causal prefixes, channel permutation, missing-data masks and loss gradients.

References: [imaginary coherency](https://pubmed.ncbi.nlm.nih.gov/15351371/),
[focal loss](https://arxiv.org/abs/1708.02002),
[SciPy coherence definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html).
