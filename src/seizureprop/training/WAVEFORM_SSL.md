# Label-free waveform adaptation for event-specific onset

This experiment tests additional pretraining without changing the downstream
model architecture or substituting patient-level clinical SOZ for seizure-specific
onset labels. It is a small controlled adaptation experiment, not a trained
foundation model or a reproduction of SPINT, POYO or BrainBERT.

## Three conditions

1. The historical onset model, reused without retraining.
2. The same initial encoder with additional target-training-only masked waveform
   pretraining, followed by the historical onset fitting recipe.
3. The same initial encoder with equal-budget target-plus-external-training
   masked waveform pretraining, followed by the same onset fitting recipe.

The first comparison measures the effect of additional self-supervision. The
third versus second condition measures the value of external data at equal
pretraining update counts. Initial encoders already received supervised ictal
training on the corresponding original training fold; do not describe them as
trained from scratch without labels.

## Pretraining

The existing 64-dimensional one-second waveform encoder receives 256-Hz,
baseline-normalized windows. Eight of sixteen contiguous 16-sample blocks are
masked. A temporary 64-to-128-to-256 decoder reconstructs the hidden samples.
Smooth L1 errors are scaled by target-window RMS and averaged within windows,
then across the batch. Target-derived scale enters the loss only. Every branch
of the encoder, including amplitude summaries, receives the masked input.

Use 1,000 AdamW updates, batch size 128, learning rate 1e-4, weight decay 1e-3,
gradient-norm limit 1 and CUDA bfloat16 forward computation with float32 loss.
Keep the fixed last checkpoint; no onset labels select pretraining duration.
The mixed condition alternates 500 updates from each domain; the target-only
condition uses all 1,000 updates on its original training patients. Cycle patients
and events; sample channels and one-second time-grid positions uniformly from
each record after a two-second filter warmup. The complete available recordings
are eligible, not only their first ten ictal seconds. No onset time, SOZ, tissue
or involvement fields enter the pretraining data interface.

## Downstream controls and interpretation

Discard the decoder and retain exactly the historical non-encoder initialization.
The downstream architecture remains the 64-dimensional waveform CNN plus
channel attention, causal temporal convolutions and prefix pooling. Train it
only on the original training patients' event-specific targets. Preserve the
historical 20-epoch head warmup and five-epoch end-to-end fine-tuning schedule,
plain BCE, equal patient/event weights and validation onset-AP selection. For
comparability, retain the original 0.5 ictal / 0.25 preictal / 0.25 postictal
training clips; the latter are zero-label controls, not baseline identity inputs.
Testing supplies only the observed ictal prefix. An ictal-only training ablation
would require a separate matched comparison.

Keep the original five patient folds, all usable channels and the primary
10-second last-prefix onset readout. Pretraining excludes each fold's held-out
patients and all previously reserved external validation/test patients. Freeze
all new selected checkpoints before evaluating new test predictions. Report
event-averaged patient-macro AP and AUROC, with paired patient AP differences
and explicitly exploratory intervals. Reconstruction improvement alone is not
evidence of better onset localization. Clinical event start is supplied; this
experiment does not validate automatic event detection or propagation pathways.

The private driver saves label-free sampling plans, source/cache hashes, the
locked protocol, recoverable optimizer states and training coverage. Verification
reconstructs metrics, checks unchanged control files and replays original-dtype
GPU predictions. Do not modify a locked protocol based on held-out results.
