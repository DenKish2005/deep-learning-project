# F-02 examples from the original V1 predictions

Use the saved predictions from the original Clean CNN and Robust CNN evaluations to build examples for the final report. The deliverables are six figure panels, a CSV with the selected images and predictions, and a local record of how to reproduce the outputs.

## Rules for this work

- Keep all repository changes and generated files local. Make no remote or public writes, including pushes, pull requests, or uploads.
- Before any long run, time a short, representative sample. Tell the user the estimated duration and what it is based on, then stop and wait for their go-ahead before starting the full run. Apply the same rule to lengthy verification.
- Read and use the repository docs throughout. Update them as work progresses. Before marking the task complete, check that the docs match the code, outputs, and verification results.

## 1. Verify the original predictions

- [x] Read the [F-02 analysis plan](ERROR_ANALYSIS.md), the [current project status](../CURRENT_STATUS.md), and the [original evaluation table](../../report/core_v1/raw_results.csv).
- [x] Locate the 12 seed-42 prediction archives for Clean CNN and Robust CNN under noise, blur, and darkening at severity levels 3 and 5. Verify each archive against its SHA-256 in the original evaluation table.
- [x] For each condition, verify that both models saw the same 10,000 original IDs and true labels, that the published input hashes match across the pair, and that scoring the saved predictions reproduces the published correct counts.

## 2. Add support for the original predictions

- [x] Extend the [existing F-02 script](../../scripts/analyze_f02.py) with a mode that reads the original V1 predictions. Reuse the existing grouping and figure code where it fits.
- [x] Split the results for each condition into four groups based on whether Robust fixed an error, Robust introduced an error, both models were wrong, or both models were correct. Select up to four images per group in ascending order by ID and keep empty groups visible.
- [x] Write the new CSV and panels to a separate local output directory. Preserve the published CPU replay figures, tables, and manifest.

## 3. Time a short trial

- [x] Process one condition and render one panel. Severe blur took 7.22 seconds on CPU, including startup, file verification, reconstruction, and rendering.
- [x] Report the full-job estimate. The estimate was 20–45 seconds for six panels on CPU, so the run could proceed as a short job.

## 4. Generate and verify the evidence

- [x] Generate six panels and one CSV. The 12 source hashes, output hashes, and command are in the local provenance record. The full run took 12.34 seconds.
- [x] Verify all six group totals and all 96 selected IDs against the saved predictions. The 26 focused tests and the known-identical replay check passed.
- [x] Inspect all six panels. All six reconstructed normalized-input hashes matched the original condition hashes.

## 5. Update and check the docs

- [x] Log progress and results in the [project status](../CURRENT_STATUS.md) and [reproduction notes](../REPRODUCIBILITY.md#f-02-examples-from-original-v1-predictions). Preserve the original evaluation and CPU replay records for comparison.
- [x] Verify that the documented command matches the implemented CLI and recorded invocation, the listed local outputs exist, and the docs describe the completed checks and limits accurately.
