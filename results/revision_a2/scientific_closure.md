# SCALE-Former Revision A2: Scientific Closure

## Status

Scientific experiments: COMPLETE
Numerical verification: PASSED
Statistical analysis: PASSED
Publication figure audit: PASSED
Artifact integrity: PASSED
Final manuscript integration: PENDING

Date: 2026-12-12

## 1. Research Question

Does SCALE-Former maintain its reconstruction advantage
when the deterministic random observation-mask assignments
are changed across measured CSI samples?

## 2. Experimental Protocol

- Dataset: DICHASUS-005x.
- Training runs: 0053, 0054 and 0055.
- Validation run: 0056, containing 5,220 samples.
- Final-test run: 0057, containing 5,001 samples.
- Receive antennas: 32.
- Frequency subcarriers: 1,024.
- Observed frequencies per sample: 51.
- Requested observation density: 5%.
- Actual observation density: 4.98046875%.
- Training seeds: 7, 42 and 123.
- Original evaluation base seed: 42.
- Additional base seeds: 100100000 to 102000000,
  in increments of 100000.
- Sample-level seed: base seed + sample index.
- Identical mask assignments across compared methods.
- Nine original neural checkpoints retained.
- Training-only normalization statistics retained.
- Batch size: 8.
- Neural inference: CUDA FP16 autocast.
- Interpolation: FP32.
- Retraining and fine-tuning: none.

The protocol was frozen before additional evaluation.

## 3. Numerical Reproduction

The original base-seed-42 results were successfully
reproduced on both evaluation splits.

Frozen absolute reproduction tolerances:

- Interpolation: 0.001 dB.
- Learned models: 0.01 dB.

Both full-grid and missing-region NMSE checks passed.

## 4. Experimental Workload

| Component | Validation | Final test |
|---|---:|---:|
| Additional assignments | 20 | 20 |
| Samples per assignment | 5220 | 5001 |
| Sample-mask combinations | 104400 | 100020 |
| Aggregate method/seed results | 200 | 200 |
| Reconstruction evaluations | 1044000 | 1000200 |

Total additional reconstruction evaluations: 2044200.

These are repeated evaluations of existing CSI samples,
not 2044200 independent measurements.

## 5. Missing-Region NMSE Results

All numerical values are in dB.

| Split | Method | Mean | Mask SD | Training-seed SD |
|---|---|---:|---:|---:|
| Validation | Interpolation | -25.5313 | 0.0565 | N/A |
| Validation | CNN | -26.0930 | 0.0553 | 0.0416 |
| Validation | Transformer | -28.6401 | 0.0532 | 0.0553 |
| Validation | SCALE-Former | -30.4772 | 0.0544 | 0.0861 |
| Final test | Interpolation | -25.4721 | 0.0546 | N/A |
| Final test | CNN | -26.0238 | 0.0566 | 0.0449 |
| Final test | Transformer | -28.4946 | 0.0475 | 0.0495 |
| Final test | SCALE-Former | -30.2036 | 0.0490 | 0.0732 |

Mask SD is the sample standard deviation across the
20 assignment means.

Training-seed SD is the sample standard deviation across
the three training-seed means averaged over assignments.

The original base-seed-42 evaluation is excluded from
the additional robustness statistics.

## 6. Paired Baseline Comparisons

Positive gains favor SCALE-Former.

| Split | Baseline | Mean gain | Gain SD | Minimum gain | Wins/Ties/Losses |
|---|---|---:|---:|---:|---|
| Validation | Interpolation | 4.9459 | 0.0408 | 4.8535 | 20/0/0 |
| Validation | CNN | 4.3842 | 0.0405 | 4.3016 | 20/0/0 |
| Validation | Transformer | 1.8371 | 0.0258 | 1.7958 | 20/0/0 |
| Final test | Interpolation | 4.7314 | 0.0351 | 4.6735 | 20/0/0 |
| Final test | CNN | 4.1798 | 0.0375 | 4.1196 | 20/0/0 |
| Final test | Transformer | 1.7090 | 0.0184 | 1.6743 | 20/0/0 |

The final-test improvement over the Transformer
corresponds to a 32.53 percent reduction in
geometric-mean linear NMSE.

## 7. Scientific Integrity

- All 35 frozen input fingerprints verified.
- Frozen protocol fingerprint unchanged.
- All 44 evaluation artifacts validated.
- All 400 additional result rows retained.
- All 40 control result rows retained.
- Maximum observed-value error: zero.
- No reported nonfinite predictions.
- No reported CUDA out-of-memory failures.
- Peak PyTorch allocated GPU memory: 260.65 MiB.
- All 12 original analysis output fingerprints verified.
- All four refined figure fingerprints verified.
- Original paper artifacts unchanged.

Frozen protocol SHA-256:

15117C3C1DABF3BF93F0F589349A21E0C2D3A87AB6AF32703327448C403216E9

## 8. Scientific Interpretation

SCALE-Former achieved better assignment-mean
reconstruction performance than all three baselines
under every additional evaluated mask assignment
on both evaluation splits.

The original final-test improvement over the
Transformer was approximately 1.7121 dB.
The additional-assignment mean improvement was
approximately 1.7090 dB.

The results support robustness to random observation-mask
reassignment at the evaluated observation density.

SCALE-Former does not exhibit the lowest mask-assignment
or training-seed variability among all compared methods.

## 9. Limitations

- Evaluation remains within the DICHASUS-005x campaign.
- Observation density is fixed at approximately 5 percent.
- Observations are not deliberately noise-corrupted.
- The same trained checkpoints are reused.
- Evaluation samples are reused across assignments.
- The 60 crossed training-seed and mask-assignment results
  per learned architecture are not independent observations.
- Validation and final-test statistics are reported separately.
- Run 0057 results were previously known; this experiment
  is not a new globally untouched test.
- Assignment-level wins do not imply superiority on
  every individual CSI sample.
- Independent-environment generalization remains unverified.

## 10. Publication Artifacts

Authoritative statistics:

results/revision_a2/analysis/summary.csv
results/revision_a2/analysis/paired_summary.csv
results/revision_a2/analysis/analysis_summary.json

Approved vector figures:

results/revision_a2/publication_v2/fig_multimask_nmse_v2.pdf
results/revision_a2/publication_v2/fig_multimask_paired_gain_v2.pdf

Reproducibility scripts:

scripts/freeze_multimask_protocol.py
scripts/evaluate_multimask.py
scripts/analyze_multimask.py
scripts/refine_multimask_figures.py

## 11. Git Provenance

| Stage | Commit |
|---|---|
| Original manuscript baseline | d5d473b |
| A2.3 Protocol freeze | 2ac6667 |
| A2.4 Evaluator implementation | 6ded90d |
| A2.5 GPU smoke tests | cbbbc3e |
| A2.6 Numerical reproduction | 13e2c60 |
| A2.7 Full validation | 5b70d8b |
| A2.8 Full final test | 6d84bfa |
| A2.9 Statistical analysis | 9542c62 |
| A2.10 Publication figures | 34f2b9a |

## 12. Manuscript Integration Requirements

- Correct the sample-specific mask-generation description.
- Add the multiple-mask evaluation methodology.
- Add the robustness statistics table.
- Include the approved publication figures.
- Update the abstract, discussion and conclusion.
- Explicitly distinguish mask robustness from
  environmental generalization.
- Preserve the original primary comparison results.
- Update reproducibility and code availability information.

The main manuscript source is not tracked in this
repository and final manuscript integration is pending.

## 13. Final Decision

Revision A2 scientific and computational work is closed.

No additional training or inference is required for A2.

The remaining manuscript integration will be performed
during the consolidated manuscript revision.
