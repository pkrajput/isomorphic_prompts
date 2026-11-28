# I/O transformation experiments for code language models

Replication code for *Memorization Diagnostics for Code LLMs Should Be Architecture
and Scale Aware*. This repository provides I/O transformations, validation masks,
generation and test runners, and static and dynamic opcode analysis.

Benchmark prompts and test oracles are distributed separately from the code.
The updated dataset link will be added after publication. Saved model responses
and test outcomes are not included. You can use the released prompts to run new
experiments, or supply saved responses and outcomes for the analysis scripts.

## Validated cohorts

| Benchmark | Source records | Main affine retained | Main excluded | Common affine/base/cubic | Common excluded | Additional exclusions vs affine |
|---|---:|---:|---:|---:|---:|---:|
| BigOBench | 640 | 621 | 19 | 577 | 63 | 44 |
| EffiBench | 338 | 322 | 16 | 293 | 45 | 29 |
| MBPP | 257 | 241 | 16 | 240 | 17 | 1 |

BigOBench has 302 distinct problem IDs in the main cohort and 281 in the common
cohort. Repeated IDs remain distinct records. Other retained datasets have one
record per ID. Use `manifests/io_cohort_manifest.csv` for the main analysis and
`manifests/alternative_row_mask.csv` for all four alternative-family conditions,
including Original and Affine. Source indices are zero-based and are not the
indices of filtered files. Row/prompt hashes and expected runner IDs accompany
the alternative mask. MBPP's integer task IDs trigger the historical runner's
`SHA256(source_file:row_index)[:16]` fallback ID.

The screen checks active transformations, supported test extraction, exact
textual I/O round trips, stored-test reproduction, and the presence of the
original prompt and generated contract. Failing records are excluded. These
checks are automated; the retained transformed prompts have not been checked by
human reviewers. The checks do not assess every oracle's semantics. Candidate
success is not used to select records.
For mean success, compute `100 * mean_i(c_i / n_i)` over the same retained rows,
normally with five saved completions per row; this is not any-pass rate.

## Experimental conditions

- Full affine: `x' = 2*x - 94` for the archived seed-42 run, on both sides.
- Base conversion: reinterpret a decimal integer's digit string in base 16
  and emit its decimal value; for example, `42 -> 66`. Inversion formats the
  encoded decimal value in hexadecimal and reads those digits as decimal.
- Cubic: use the exact saved `x**3 + c` parameters and released inverse,
  including its floating cube-root limitations; failed records are excluded.
- Synonym-20% / Synonym-40% and dead-code variants retain the saved prompts.
- Out-only: original inputs, encoded expected outputs.
- In-only: encoded inputs, original expected outputs.

The Gemma comparison uses **50 distinct retained tasks per benchmark**, with
the same tasks in all six conditions. The Out-only and In-only payloads for this
comparison are included in the data release. The script
`scripts/prepare_gemma_partial_followup.py` prepares these two conditions. Original worked examples remain as
saved in Full ISO. BigOBench uses the saved Full-ISO public/private test suite;
the archived Original additionally includes generated tests. This inherited
suite difference must be reported when interpreting comparisons.

The historical `--iso_dec_only` / `--oracle_help_inputs` route is **oracle-assisted
Full ISO**, with decoded examples and encoded outputs. Its legacy names and
metadata are preserved for archived-run compatibility. It is not the validated
In-only condition. Do not relabel its old results.

## Code layout

- `change_prompts/`: preserved transformations, adapters and legacy prompt tools.
- `generation_and_testing/`, `unittests/`: historical generation and oracle runners.
- `opcode_analysis/`: recursive **static** disassembly diagnostics; these counts
  describe compiled instructions and are not executed runtime counts.
- `scripts/`: runtime tracer, native callback, Gemma comparison,
  one-sided contract validation, paired summaries and figure generation.
- `manifests/`: main/common row masks and revision-code source hashes.
- `tests/test_revision_release.py`: small synthetic contract, static and runtime
  checks. It never contacts a model API or launches a benchmark trace job.

## Local setup

Install `requirements.txt` in your own environment. Dynamic opcode analysis is
pinned to **CPython 3.14.10**, Linux Landlock ABI >=3, and `libseccomp.so.2`.
The original oracle worker uses the system `/usr/bin/python3` (3.12 in the saved
run); static opcode diagnostics must record their own Python version.

```sh
export EMSE_ARCHIVE_ROOT=/path/to/recovered/experiments/feb
export EMSE_PYTHON314=/path/to/python3.14
"$EMSE_PYTHON314" scripts/build_dynamic_native.py
python -m unittest discover -s tests -v
"$EMSE_PYTHON314" -m unittest discover -s tests -v
```

`EMSE_ARCHIVE_ROOT` defaults to this repository and must contain `datasets/`,
`results/` and the original `unittests/` modules. Archived jobs require original
source-row ordering. Do not point those jobs at compacted filtered datasets
without mapping their indices back through the masks. Locally generated evidence
and native binaries are ignored by Git.

## Recheck the masks and start from the released data

The actual independent validator is included as `scripts/validate_io_datasets.py`.
It derives all three family masks from the source payloads using the released
methods, regenerates saved tests and contracts, checks exact inverse/forward
round trips and MBPP support/syntax, then compares its newly derived decisions
with the frozen manifests. It does not infer validity from those manifests.
Use the **unfiltered** original source archive to reproduce exclusions:

```sh
python scripts/validate_io_datasets.py --archive-root /path/to/original/archive \
  --output evidence/revalidated_io
```

The default requires datasets only. `--verify-saved-prompts` additionally checks
saved Gemini base/cubic log identities if available; `--write-filtered` exports
the four common datasets. `prepare_dataset_release.py` packages already-verified
masks, which is a separate step from validation.

Users starting with the extracted new dataset release can run fresh generation
and testing directly. The staging utility gives the historical runner its
expected folder names and writes a mapping from **new filtered** row indices to
original archive indices. Use a new result directory; never resume an old run
with compacted data. This MBPP example needs no old generations or outcomes:

```sh
python scripts/stage_filtered_run.py --release-root /path/to/extracted-release \
  --cohort main_affine --dataset mbpp --conditions original iso_affine \
  --output datasets/new_mbpp_main
# Supply your own config.yaml credentials before explicitly starting inference.
bash generation_and_testing/pipeline_generate_and_test.sh \
  --dataset mbpp --model gemini-2.0-flash --original \
  --datasets_root datasets/new_mbpp_main --out_dir results/new_mbpp_main
bash generation_and_testing/pipeline_generate_and_test.sh \
  --dataset mbpp --model gemini-2.0-flash \
  --datasets_root datasets/new_mbpp_main --out_dir results/new_mbpp_main
```

For the family comparison, stage `--cohort alternative_common --conditions
original iso_affine iso_base_conv iso_cubic`; all four then have the same rows.
Add `--iso_family base_conv` or `--iso_family cubic_int` to the runner for those
conditions. Preserve `row_index_map.csv` with the new outputs. These are new
inference commands. The frozen Out-only and In-only payloads use the separate
50-task-per-dataset Gemma comparison cohort.

## Reproduce from saved records

Place the saved, identity-verified `saved_outcomes.csv` in
`evidence/recovered_data/`; it is an explicit external input, not distributed here.
It contains Model, Dataset, Condition, RowIndex, CompletionIndex, RecordID,
Retained and Pass columns. Provide the matching saved source generations under
`EMSE_ARCHIVE_ROOT/results/`. Resolve repeated completion keys consistently with
the original audit (last saved matching entry); segregate early `H[...]` base
prototypes before joining and verify final prompt/parameters.

The full tracer preserves every observation's multiplicity while caching
identical code plus identical effective oracle. It traces generated Python
regions recursively, excludes runner/library internals, and records failed or
censored coverage separately. Static counters, native-library internals and
runtime instruction counts must not be conflated.

```sh
# These commands execute saved candidate code; run only when ready.
python scripts/run_dynamic_opcode_full.py --prepare-only
python scripts/run_dynamic_opcode_full.py --workers 16
python scripts/summarize_dynamic_opcode_full.py
python scripts/plot_dynamic_opcode_full.py --paper
```

The fixed historical scope is five models, four conditions and 118,400 saved
completion observations. The assertions intentionally reject incomplete inputs.
Gemma tracing uses `run_gemma_dynamic_opcode.py`; the combined final plots are
produced by `plot_five_model_dynamic.py`. These figure scripts read locally
computed summaries and write local PDFs/PNGs.

## Gemma architecture comparison

`prepare_gemma_followup.py` reproduces the frozen seed-42, 50-ID-per-benchmark
selection and exact archived prompts/oracles. Prefer the already-frozen
model-independent prompt/oracle payloads supplied with the dataset release.
Place the base and partial payloads/design files in their corresponding
`evidence/gemma_architecture_followup/` and
`evidence/gemma_partial_contract_followup/` directories. No sampling uses results.

`prepare_gemma_partial_followup.py` reproduces and inverts each test side before
mixing Original and Full ISO. It retains baseline outcome hashes for later paired
analysis; those outcomes must be provided locally. Calibrate the one-sided
oracle harness with twelve synthetic correct/wrong-side cases:

```sh
python scripts/analyze_gemma_partial_followup.py --calibrate
```

Generation is an explicit separate action and can incur API costs. The runner
reads `GOOGLE_API_KEY` or `GEMINI_API_KEY` from the environment; it never reads a
personal credential database. `run_gemma_followup.py --models ...` and
`run_gemma_partial_followup.py --models ...` resume the frozen design. Analysis
uses `analyze_gemma_followup.py` and `analyze_gemma_partial_followup.py`; do not
substitute any-pass rate for the per-record mean.

For compatibility with saved runs, script and directory names retain `followup`,
and the saved condition keys retain `Enc-only` (Out-only in the paper) and
`Dec-only` (In-only in the paper).

## Data and licensing

The [earlier dataset archive](https://zenodo.org/records/19248561) provides source
provenance. It predates the validated cohorts listed above. Use the updated
release and its manifests for new runs once its link is available here.

The dataset package includes `SOURCE_AND_LICENSE_STATUS.json` with source and
licensing information. Consult it and the original benchmark terms when reusing
or redistributing data.

The validated deposit excludes the historical oracle-assisted archive because
some main-mask rows lack transformed tests. Its legacy code remains available
for archive interpretation; it is not included as validated released data.

To reconstruct the data-only archive after the validator succeeds:

```sh
python scripts/prepare_dataset_release.py --archive-root /path/to/unfiltered/archive \
  --followup-root /path/to/frozen-followup-parent \
  --validation-summary evidence/revalidated_io/validation_summary.json \
  --output /path/to/deposit-staging
```

The staging directory must already contain the reviewed `README.txt` and
`SOURCE_AND_LICENSE_STATUS.json` distributed alongside the prepared deposit.
