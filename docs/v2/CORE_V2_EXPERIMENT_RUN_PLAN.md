# Run the approved RobustNet V2 experiments

Train the approved RobustNet V2 models for 100 epochs, evaluate their saved weights, and produce the comparison tables. The 24-run queue covers the held-out corruption comparison and the 100-epoch Clean/Robust comparison. The 51-run queue also measures the contribution of individual model components.

## Rules for this work

- Keep the code, logs, checkpoints, predictions, and results local. Make no remote or public writes, including pushes, pull requests, or uploads.
- Before each long operation, make a fresh estimate from a short timing trial. Reuse a recent representative local trial if conditions still match. Tell the user the expected duration and assumptions. Prepare, test, and give the user the exact command to check progress. Stop and wait for their go-ahead before launching.
- Once a long operation starts, check only that it launched and is writing its log. Give the user its PID, log location, and progress command, then return. The user will say when it is ready. Apply this handoff to training, evaluation, and any lengthy verification or aggregation.
- Read and update the repo docs as work progresses. Record active-run updates in Git-ignored local notes. Freeze Git-visible files and the run environment through any resume attempts, because the trainer and evaluator check checkout identity. Update the tracked docs after each completed stage and verify them against the evidence at the end.

## 1. Confirm the approved queue and prepare the local run

- [x] Read the [V2 protocol](PROTOCOL.md), [decision log](DECISIONS.md), [V2 reproduction guide](REPRODUCIBILITY.md), and [local pilot measurements](../REPRODUCIBILITY.md#robustnet-v2-local-gpu-pilots).
- [ ] Obtain the recorded team decision and the approval document at `docs/v2/approval.json`. The team lead and independent reviewer must be different people. Verify the protocol hash, scope, and exact run IDs and config hashes against the checked dry run. A go-ahead to launch is a separate checkpoint from team approval of the experimental scope. The December 10 preflight found no approval file.
- [x] Dry-run both candidate scopes. The 24-run scope uses `--variants M01 M02 L02 L03 L05 L06 L08 L09`. The 51-run scope uses the runner's default variant list. Both use seeds 42, 123, and 2026. The resulting plans match the published configs, with 384 and 816 evaluation conditions respectively and 100 epochs per run. After scope approval, launch only the matching candidate and choose weights by clean validation accuracy.
- [x] Verify CUDA, the 45,000 training and 5,000 validation IDs, frozen split and normalization, and available storage. The RTX 4060 Ti environment matches the timing pilot and the disk had about 231 GiB free. Save the checked plans and `preflight.json` under `tmp/core-v2-task3/`.

## 2. Estimate training and test the progress command

- [x] Recompute the estimates from the saved RTX 4060 Ti pilot timings after confirming the same environment and training code. The 24-run estimate is 8.07 training hours plus about 9 evaluation minutes. The provisional 51-run estimate is 16.42 training hours plus about 19 evaluation minutes. The 51-run estimate uses proxy rates for M04–M07. Totals with 25% planning headroom are 10.27 and 20.92 hours respectively.
- [x] Test the live-log command against existing epoch output and verify it follows new lines at the exact launch path. Consult the log commands below.
- [x] Receive the user's launch go-ahead for the 24-run training selection after sharing the runtime estimate and progress command.

Run this from the project root to see which model and epoch are running.

```bash
tail -n 20 -F -- tmp/core-v2-task3/training.log
```

Press `Ctrl+C` to close the log viewer. Training continues in the background. Each line shows the run ID, completed epoch, validation accuracy, and epoch time. Use `tmp/core-v2-task3/training.pid` to identify the process and `training.exit` to read its exit status once it finishes. If the process stops before it writes an exit status, inspect the log and checkpoint directory before resuming.

## 3. Start the approved training and hand it back

- [x] Test the detached launcher with a harmless process. The first `nohup`-only probe did not survive the command session. The `setsid --fork` probe survived and wrote its log and exit status after the initiating command returned.
- [x] Save the launch command and environment settings and start the selected training queue. The local PID, log, and exit status are under `tmp/core-v2-task3/`. The queue matched the checked 24-run plan.

```bash
# Example for the reduced scope. For the full scope, use scope_flags=().
run_dir=tmp/core-v2-task3
scope_flags=(--variants M01 M02 L02 L03 L05 L06 L08 L09)
setsid --fork bash -c '
  pid_file=$1
  exit_file=$2
  shift 2
  printf "%s\n" "$$" > "$pid_file"
  "$@"
  result=$?
  printf "%s\n" "$result" > "$exit_file"
  exit "$result"
' bash "$run_dir/training.pid" "$run_dir/training.exit" \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python -u -m scripts.run_v2 --device cuda --workers 0 \
  --seeds 42 123 2026 "${scope_flags[@]}" --approval docs/v2/approval.json \
  --root "$run_dir/checkpoints" >> "$run_dir/training.log" 2>&1 < /dev/null
```

- [x] Confirm the process and initial epoch and hand off the progress command, PID, and runtime estimate. Resume verification after the user reports completion.

## 4. Verify training, then hand off evaluation

- [x] Check the successful exit status and verify all 24 checkpoint and history records with the same configuration. Each ran for 100 epochs and 35,200 updates. The queue took about 7 hours 48 minutes. The verification summary is in `tmp/core-v2-task3/training-verification.json`.
- [x] Estimate evaluation using the local validation benchmark and a short prediction write-and-read trial. The estimate is 10.2 minutes for 384 conditions, or 12.8 minutes with 25% planning headroom. The free disk space exceeds the projected output. The evaluation progress command passed its live-log check.
- [ ] Run the evaluator in the same detached setup with `evaluation.log`, `evaluation.pid`, and `evaluation.exit`. Use `src.evaluate_v2 --training-root "$run_dir/checkpoints" --approval docs/v2/approval.json --output-root "$run_dir/evaluation" --device cuda --batch-size 256`. The evaluator begins only after checkpoint verification and approval. Return after confirming startup, and wait for the user to report that it is ready.

```bash
tail -n 20 -F -- tmp/core-v2-task3/evaluation.log
```

The evaluator logs a line for each completed 16-condition model evaluation. Its output directory contains the individual condition summaries and prediction files.

## 5. Check the results and finish the documentation

- [ ] After the user reports evaluation is ready, verify that all 384 or 816 conditions and their prediction files are present and match the approved checkpoints. Run `scripts.aggregate_v2 --approval docs/v2/approval.json --training-root "$run_dir/checkpoints" --evaluation-root "$run_dir/evaluation" --output "$run_dir/tables"` to validate and build the results. If this verification or aggregation is lengthy, repeat the estimate, approval, and detached handoff steps first.
- [ ] Check the held-out corruption comparisons and the 40-versus-100-epoch clean-accuracy comparison across all three seeds. For the 51-run scope, also check the component comparisons. Record actual elapsed times, failures, exclusions, output locations, and checks in [project status](../CURRENT_STATUS.md) and the [reproduction notes](../REPRODUCIBILITY.md).
- [ ] Before closing the task, compare the docs with the approved scope, launch commands, logs, manifests, and tables. Verify the documented paths and flag any open checks, including independent reproduction by another teammate.
