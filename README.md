# I/O transformation experiments for code language models

Replication code for *Memorization Diagnostics for Code LLMs Should Be Architecture
and Scale Aware*: prompt transformations, generation and test runners, validation
masks, and static and dynamic opcode analysis.

## Install and extract the data

Download `datasets_iso_updated.zip` from [Zenodo](https://doi.org/10.5281/zenodo.24636389).

Run the commands below from the repository root. Use Python 3.12 for
generation and testing; dynamic opcode analysis has separate requirements below.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
unzip /path/to/datasets_iso_updated.zip -d datasets/release
```

The separate dataset archive contains benchmark JSONL files under `BigOBench/`,
`Effibench/`, and `mbpp/`, plus cohort masks under `manifests/` and validation
files under `validation/`. Set `--release-root` below to the extracted directory
containing these folders. Consult the archive's `SOURCE_AND_LICENSE_STATUS.json` and the
original benchmark terms for data reuse.

For Gemini generation, create a local `config.yaml` with `api_key: YOUR_API_KEY`.
Other backends use `openrouter_api_key` or an optional `hf_token`. Supported model
keys are listed in `generation_and_testing/gen_models.py` (`MODEL_CONFIGS`).

## Run a fresh experiment

Stage a cohort before running the generation-and-test pipeline. This MBPP example
runs Original and full affine ISO with five completions per task:

```sh
python scripts/stage_filtered_run.py --release-root datasets/release \
  --cohort main_affine --dataset mbpp --conditions original iso_affine \
  --output datasets/new_mbpp_main
bash generation_and_testing/pipeline_generate_and_test.sh \
  --dataset mbpp --model gemini-2.0-flash --original \
  --datasets_root datasets/new_mbpp_main --out_dir results/new_mbpp_main
bash generation_and_testing/pipeline_generate_and_test.sh \
  --dataset mbpp --model gemini-2.0-flash \
  --datasets_root datasets/new_mbpp_main --out_dir results/new_mbpp_main
```

Use `--dataset bigobench` or `--dataset effibench` for the other benchmarks.
The main cohorts contain 621, 322, and 241 rows for BigOBench, EffiBench, and MBPP,
respectively. Preserve the staged `row_index_map.csv` alongside the outputs:
filtered row indices differ from source row indices, and repeated BigOBench IDs
represent distinct records. Use a new output directory for each staged cohort;
resume only runs using the same staged data.

For the transform-family comparison, stage `--cohort alternative_common --conditions
original iso_affine iso_base_conv iso_cubic`. This selects the same 577, 293, and
240 rows in all four conditions. Run Original and Affine as above, then use
`--iso_family base_conv` and `--iso_family cubic_int` for the other families.
For synonym and dead-code controls, stage `synonym_20`, `synonym_40`, or `deadcode`
with `--cohort main_affine`, and pass the corresponding `--fuzz` value to the
pipeline.

Report mean success as `100 * mean_i(c_i / n_i)` over the same retained rows,
where `c_i` is the number of successful completions among `n_i` attempts for row
`i`. This differs from the fraction of tasks with at least one success.

## Transformation conditions

- Full affine ISO transforms both inputs and outputs using `x' = 2*x - 94`.
- Base conversion reads decimal digits in base 16 and emits the decimal value
  (`42 -> 66`); the inverse formats the value in hexadecimal and reads those
  digits as decimal.
- Cubic uses the supplied `x**3 + c` parameters and inverse, including its
  floating cube-root limitations.
- Synonym-20%, Synonym-40%, and dead-code conditions use the supplied prompts.
- Out-only uses original inputs and encoded expected outputs.
- In-only uses encoded inputs and original expected outputs.

The masks check supported test extraction, exact I/O round trips, stored-test
reproduction, and prompt/contract presence independently of candidate success.
These automated checks do not establish the semantics of every oracle.
To recompute masks from **unfiltered source data**, run:

```sh
python scripts/validate_io_datasets.py --archive-root /path/to/unfiltered/archive \
  --output evidence/revalidated_io
```

## Opcode analysis

`opcode_analysis/` provides recursive static disassembly counts. These describe
compiled instructions, not executed instructions; record the Python version used.
Dynamic tracing in `scripts/` counts executed instructions in generated Python
code, excludes runner/library internals, and reports failed or censored coverage
separately. Native-library internals are outside these Python opcode counts.

The saved-record dynamic pipeline expects user-supplied generations under
`$EMSE_ARCHIVE_ROOT/results/`, matching source-order datasets under `datasets/`,
and the original `unittests/` modules. Supply
`evidence/recovered_data/saved_outcomes.csv` with columns `Model`, `Dataset`,
`Condition`, `RowIndex`, `CompletionIndex`, `RecordID`, `Retained`, and `Pass`.
Its fixed scope is five models, four conditions, and 118,400 completion
observations; its assertions require the complete input set. Do not pass staged,
compacted datasets to this source-indexed analysis.

Dynamic tracing requires CPython 3.14.10, Linux Landlock ABI >=3, and
`libseccomp.so.2`. The oracle worker uses `/usr/bin/python3` (3.12 in the reference
run). With these dependencies and saved records available:

```sh
export EMSE_ARCHIVE_ROOT=/path/to/experiment-root
export EMSE_PYTHON314=/path/to/python3.14
"$EMSE_PYTHON314" scripts/build_dynamic_native.py
python scripts/run_dynamic_opcode_full.py --prepare-only
python scripts/run_dynamic_opcode_full.py --workers 16
python scripts/summarize_dynamic_opcode_full.py
python scripts/plot_final_dynamic.py
```

Lightweight synthetic checks are available with
`python -m unittest discover -s tests -v` and do not call model APIs.
