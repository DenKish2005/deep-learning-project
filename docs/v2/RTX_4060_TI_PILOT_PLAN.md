# RobustNet V2 pilot on the RTX 4060 Ti

Measure how long four representative V2 models take on the local GPU. Use the results to estimate the training and evaluation cost of the proposed 24-run and 51-run queues. The deliverables are local pilot logs, a timing summary, and a reproduction record in the project docs.

## Rules for this work

- Keep repository edits, logs, checkpoints, and measurements local. Make no remote or public writes, including pushes, pull requests, or uploads.
- Before any long run, time a short representative sample. Report the likely duration and the basis for the estimate, then stop and wait for the user's go-ahead. Apply this rule to lengthy verification as well.
- Read and use the repository docs. Update them as work progresses, then check the final documentation against the actual commands, measurements, files, and limitations.
- Use only the frozen training and validation partitions. The 100-epoch experiments require separate team approval.

## 1. Verify the setup and dry-run the pilot configurations

- [x] Read the [V2 reproduction guide](REPRODUCIBILITY.md#пилоты-и-бюджет), [protocol](PROTOCOL.md), [decision log](DECISIONS.md), and [published pilot report](../../report/core_v2/README.md).
- [x] Check CUDA and the frozen training and validation inputs. The CUDA smoke test passed on the RTX 4060 Ti using driver 595.112.07, Python 3.14.4, PyTorch 2.9.0+cu126, and CUDA 12.6. The loader verified 45,000 training and 5,000 validation IDs.
- [x] Dry-run M01 Clean, M02 Robust, M03 paired-training baseline, and M08 full RobustNet V2. Use seed 42, batch size 128, zero data-loader workers, and the same CUDA settings for each sequential pilot.
- [x] Create the local run directory `tmp/v2-4060-ti.XUc48i` and save `preflight.json` and `full-plan.json` there.

```bash
mkdir -p tmp
pilot_root=$(mktemp -d tmp/v2-4060-ti.XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.run_v2 --dry-run --device cuda --workers 0 \
  --pilot-epochs 1 --seeds 42 --variants M01 M02 M03 M08 \
  --export-plan "$pilot_root/full-plan.json"
```

## 2. Time the short trial and pause

- [x] Run the four configurations on 2,048 training and 512 validation images. The short queue finished in 10.28 seconds. Its four verified run directories are under `tmp/v2-4060-ti.XUc48i/subset/`.

```bash
.venv/bin/python -m scripts.run_v2 --device cuda --workers 0 \
  --pilot-epochs 1 --seeds 42 --variants M01 M02 M03 M08 \
  --train-limit 2048 --val-limit 512 --root "$pilot_root/subset" \
  --export-plan "$pilot_root/subset-plan.json"
```

- [x] Scale the measured training time from 16 to 352 optimizer updates and validation time from 512 to 5,000 images. The projected epoch times are 16.6 s for M01, 9.2 s for M02, 13.4 s for M03, and 16.3 s for M08. Adding 7.70 s of measured queue overhead gives 63.2 s total. A 25% planning allowance on the scaled epoch times gives a rounded range of 45–80 s. Record the inputs and formula in `tmp/v2-4060-ti.XUc48i/subset-estimate.json`.
- [x] Report the estimate to the user and pause. The user approved the four full-epoch pilots on December 10.

## 3. Run and verify the full-epoch pilots after approval

- [x] Run one full epoch per configuration. The queue took 49.78 seconds. The histories and checkpoints are in `tmp/v2-4060-ti.XUc48i/full/`, and the elapsed time and runner output are in `full-wall-seconds.txt` and `full.log`.

```bash
.venv/bin/python -m scripts.run_v2 --device cuda --workers 0 \
  --pilot-epochs 1 --seeds 42 --variants M01 M02 M03 M08 \
  --root "$pilot_root/full"
```

- [x] Verify all four runs with `--verify-only`. Each used 45,000 training images, 5,000 validation images, and 352 optimizer updates. Verification took 1.84 seconds. All four succeeded on the first attempt.
- [x] Measure inference speed on the 512 fixed validation images for M01, M03, and M08. The bounded benchmark took 5.83 seconds and wrote 12 measurements to `validation-benchmark.json`.

```bash
.venv/bin/python -m scripts.diagnose_v2 --device cuda \
  --benchmark-root "$pilot_root/full" --output "$pilot_root/validation-benchmark.json"
```

## 4. Estimate the queues

- [x] Estimate the 24-run queue at 8.07 GPU-hours for training and 0.15 hours for evaluation. Use three M01 runs, three M02 runs, nine M03-based held-out runs, and nine M08-based held-out runs. Use full-policy training rates for the held-out variants.
- [x] Estimate the 51-run queue provisionally at 16.42 GPU-hours for training and 0.32 hours for evaluation. Use M03 as the proxy for M04 and M05, and M08 for M06 and M07, scaled by the published laptop timing ratios. Leave the earlier [eight-pilot budget workflow](../../scripts/budget_v2.py) available for a future expanded measurement.
- [x] Document the single-GPU planning totals and the 25% allowance. Record the costs outside the measurements and the proxy assumptions in `local-budget-summary.json` and `local-queue-budget.csv`.

## 5. Update and check the docs

- [x] Record the commands, measurements, limitations, and local run directory in the [project status](../CURRENT_STATUS.md) and [local reproduction notes](../REPRODUCIBILITY.md#robustnet-v2-local-gpu-pilots). Keep the published laptop measurements available for comparison.
- [x] Check the documented commands against the logs, verify the local files, and independently recompute both budgets from the saved measurements. Confirm that M04 through M07 are identified as unmeasured variants.
