# Reproducing and Evaluating What-if Straggler Analysis for LLM Training

CSCE 555: Principles of Operating System Theory, Final Project.
Team: Bereket Ayele, Akriti Sharma.

This project reproduces the what-if straggler analysis of Lin et al., *Understanding Stragglers in
Large Model Training Using What-if Analysis* (OSDI 2025), and evaluates how accurate it is. We built
synthetic training traces in which stragglers of a known type and size are injected on purpose, so
the true slowdown is known, and compared the analyzer's answers with that truth.

The final report is submitted on Moodle as a separate PDF.

The authors' code (the "artifact", https://github.com/bytedance-seed/straggleranalysis) is **not
modified**. All of our code is in `synth/`.

## Folder contents

```
CSCE555_Straggler_Project/
├── README.md              this file
├── setup.sh               clones the artifact (pinned commit), copies synth/, installs libraries
├── run_everything.sh      runs reproduction + all experiments + figures
├── run_on_kaggle.ipynb    the same, as a notebook for Kaggle or any Jupyter
├── requirements.txt       exact library versions we used
├── synth/                 OUR CODE
│   ├── gen_trace.py         synthetic trace generator with ground truth
│   ├── wia_variant.py       runs the unmodified analyzer with a mean or median "ideal"
│   ├── run_sweep.py         runs every experiment and scores the analyzer against the truth
│   ├── make_figures.py      makes the report's figures and summary tables
│   └── compare_results.py   checks that a new run matches our reported numbers
├── results/
│   ├── reproduction/      our outputs for the authors' 3 sample traces (AR, ST, SE)
│   └── synthetic/         results_main.csv, results_sampling.csv, tables.md
└── figures/               the 2 report figures (and their 4 charts as separate images)
```

## Requirements

Linux or macOS, `git`, Python 3.11 or newer (we used 3.13). No GPU is needed: the analysis only
replays recorded timestamps. About 1 GB of free disk space.

## Quick start (3 commands)

```bash
bash setup.sh
cd straggleranalysis && source .venv/bin/activate
bash run_everything.sh
```

`run_everything.sh` takes about 20 minutes on 2 CPU cores (about 2 minutes on 32). When it finishes,
the results are in `straggleranalysis/synth_out/` and the figures in `straggleranalysis/synth_out/figures/`.

## Run on Kaggle

1. On Kaggle, create a new notebook: *Create* → *New Notebook* → *File* → *Import Notebook*, and upload
   `run_on_kaggle.ipynb`.
2. In the right-hand panel, open *Session options* and turn **Internet on** (Kaggle asks for phone
   verification the first time). A CPU session is enough.
3. In the first code cell, set `REPO_URL` to this repository's GitHub URL.
4. *Run All*. The experiments take about 10 minutes on Kaggle's 4 CPU cores. The last cells show the two
   report figures and print `PASS` if every number matches the report. The new results are saved as
   `kaggle_results.zip` in the notebook's Output tab.

## 10-second check that everything works

Inside `straggleranalysis/` with the environment active:

```bash
export PYTHONPATH="$(pwd)"
python synth/gen_trace.py --name test1 --scenario worker --dp 0 --stage 0 --factor 1.5 --out test_out
python synth/wia_variant.py --ideal mean   --metadata test_out/meta-test1.yaml --trace test_out/trace-test1.parquet --dump-dir test_out/mean   --decompose-thres 1.0 > /dev/null 2>&1
python synth/wia_variant.py --ideal median --metadata test_out/meta-test1.yaml --trace test_out/trace-test1.parquet --dump-dir test_out/median --decompose-thres 1.0 > /dev/null 2>&1
python -c "import json; print('true  ', json.load(open('test_out/truth-test1.json'))['true_S_total']); print('mean  ', json.load(open('test_out/mean/test1.json'))['blocking_slowdown']); print('median', json.load(open('test_out/median/test1.json'))['blocking_slowdown'])"
```

Expected output (one GPU slowed 1.5x; the released analyzer is 3% low, the median version is almost exact):

```
true   1.4041563907137555
mean   1.3621625156749888
median 1.401716387481486
```

## Part 1: Reproduction of the authors' results

`run_all.sh` (the authors' script) analyzes their three sample traces and compares every output with
their expected files. The only differences should be the heatmap PNG images. Our outputs are in
`results/reproduction/`.

Known issue: the artifact's `requirements.txt` does not pin versions. With pandas 3, `wia.py` stops
with `ValueError: assignment destination is read-only`. Our `requirements.txt` pins pandas 2.3.3.

## Part 2: Our code

### `synth/gen_trace.py`: synthetic trace generator

Takes one of the authors' traces as a template (same operations and dependencies), gives every
operation a clean duration (the template median for its type, plus 2% random noise on compute),
injects a straggler, and recomputes all timestamps with the authors' simulator. Writes
`trace-<name>.parquet` and `meta-<name>.yaml` (same format as the authors' traces, readable by
`wia.py`) and `truth-<name>.json` (the ground truth).

| Option | Meaning |
| --- | --- |
| `--name` | name of the trace (required) |
| `--template` | `AR` (default, 4 DP x 4 PP, 16 workers), `ST` (2 x 4) or `SE` (32 x 2) |
| `--scenario` | `worker`, `multi`, `stage`, `seqlen`, `gc` or `none` (see below) |
| `--dp`, `--stage` | which worker (`worker`) or stage (`stage`) to slow |
| `--workers` | `multi`: list like `0:0,2:3` (dp:stage) |
| `--factor` | how many times slower the affected compute operations are (k) |
| `--prob` | `seqlen` / `gc`: share of microbatches / worker-steps affected |
| `--pause` | `gc`: pause length in seconds |
| `--step-frac` | share of steps in which the straggler is active (default 1.0 = every step) |
| `--num-steps` | use only the first N steps of the template |
| `--noise` | random noise on compute durations (default 0.02) |
| `--seed` | random seed |
| `--out` | output folder (default `synth_out`) |

Scenarios: `worker` one slow GPU; `multi` several slow GPUs; `stage` every GPU in one pipeline
stage; `seqlen` random long-sequence microbatches, slow on every stage of their data-parallel rank;
`gc` a pause on random (worker, step) pairs; `none` noise only.

Ground truth (`truth-<name>.json`), with T the mean simulated step time:

| Field | Meaning |
| --- | --- |
| `true_S_total` | T(noise + straggler) / T(no noise, no straggler): what the analyzer should report |
| `true_S` | T(noise + straggler) / T(noise only): slowdown from the straggler alone |
| `true_by_dp_rank`, `true_by_stage` | slowdown when the straggler is kept on only that DP rank / stage |
| `compute_mean_inflation` | how much the stragglers raise the average compute duration (m) |
| `step_t_injected`, `step_t_noisefree` | per-step times, to get the truth for any subset of steps |

### `synth/wia_variant.py`: mean or median ideal

Runs the authors' `wia.py` unchanged, except for one rule that is swapped while it runs:
`--ideal mean` (the released behavior) gives computation operations their average duration in the
ideal run; `--ideal median` gives them the median. Takes all the usual `wia.py` options.

### `synth/run_sweep.py`: all experiments

```bash
python synth/run_sweep.py --jobs <cores> [--only main|sampling]
```

- **main**: 31 scenarios x 3 seeds = 93 traces. Each is analyzed with the mean and the median
  ideal; for seed 0 the paper's M_W and M_S metrics are also computed. Output: `results_main.csv`.
- **sampling**: one GPU slowed 2x in 10%, 25% or 100% of 44 steps; the analyzer sees only n random
  steps (n = 2, 5, 10, 20, 10 draws each, plus all 44): 123 runs. Output: `results_sampling.csv`.

Main columns of `results_main.csv`: `config`, `seed`, `true_S`, `est_S_mean`, `err_pct_mean`,
`est_S_median`, `err_pct_median`, `pred_err_pct` (error predicted by 1/m - 1),
`top_dp_ok_mean`, `top_stage_ok_mean` (was the right DP rank / stage blamed), `M_W`, `M_S`,
`replay_mean` (analyzer's own replay check; 1.0 means perfect).

### `synth/make_figures.py`: figures and tables

```bash
python synth/make_figures.py
```

Reads the two CSV files and writes the two report figures (`report_fig1.png`, `report_fig2.png`), the four
charts as separate images, and `tables.md` to `synth_out/figures/`.

## Where each report item comes from

| Report item | File |
| --- | --- |
| Reproduction numbers (Results and Analysis) | `results/reproduction/*.json` |
| Table 1 (true vs. estimated slowdown) | `results/synthetic/results_main.csv` (mean over seeds) |
| Table 2 (M_W, M_S diagnosis) | `results/synthetic/results_main.csv` (seed 0) |
| Figure 1 (a: error vs. size, b: error vs. number of slow GPUs) | `figures/report_fig1.png` |
| Figure 2 (a: measured vs. predicted error, b: profiled steps) | `figures/report_fig2.png` |
| The same charts as separate images | `figures/fig_magnitude.png`, `fig_multi.png`, `fig_bias_model.png`, `fig_sampling.png` |

## Checking your run against ours

After `run_everything.sh`, inside `straggleranalysis/`:

```bash
python synth/compare_results.py ../results/synthetic
```

It prints the largest difference from our results and `PASS` if every number in the report was reproduced.

## Tested on

- Python 3.13 with the versions in `requirements.txt` (the versions used for the report)
- Python 3.11 with numpy 1.26, pandas 2.2, scipy 1.13, matplotlib 3.8 (similar to Kaggle's image),
  running `run_on_kaggle.ipynb` end to end
