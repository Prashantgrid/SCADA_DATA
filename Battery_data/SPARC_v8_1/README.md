# SPARC v8.1 · Battery storage breakdown insurance

Reproduction code and additional analysis for *Condition-Based Insurance Pricing of Breakdown Risk in Utility-Scale Battery Storage* by Prashant Pant, Vivek Teja Tanjavooru, Holger Hesse and Thomas Hamacher.

This directory contains the model, v8.1 inputs workflow, tests, core reference outputs and a separate loss attribution analysis. The modeled plant is a 50 MW / 100 MWh battery storage system. Failure and insurance assumptions are illustrative. No observed insurance claims or commercial quotes are included.

## Results to start with

[Loss analysis](ANALYSIS.md) explains why the equipment generating most losses can differ from the equipment explaining the gap between pricing approaches. The supporting files are in [code/audit](code/audit). The archived model totals are in [main.json](code/results_v8/main.json). The additional analysis leaves the original model and its stored estimates unchanged.

## Reproduce the analysis

Use a Linux environment with Python 3.12 and Info-ZIP unzip supporting Deflate64. From this directory, install the pinned packages in a virtual environment. The quick check reads only the checked-in tables.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements-tested.txt
python code/summarize_audit.py
```

For simulation, keep the adjacent [M5BAT directory](../M5BAT_2023_04) in the checkout. The preparation script assembles its existing archive parts and downloads the dispatch file from the pinned upstream commit. It verifies both SHA-256 digests before deriving the inputs. Offline users can supply those two files directly as `data/M5BAT_04-2023_RAW.zip` and `data/isgt_profiles/BESS_PP_2024_15min.csv`.

```bash
python prepare.py
cd code
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
python -m pytest -q tests
python audit_losses.py --selection
python summarize_audit.py
```

The audit reconstructs physics for 45 scenarios and wear-law combinations. It also recomputes the no-credit maintenance variant under each law. It checks 612 annual expected-loss totals against the archived outputs, including both converter layouts, and compares the paid-claim selection experiment with its original results. All 49 original tests passed in the verification run with both source inputs. Some test cases cover earlier parameter sets.

## Optional full experiment suite

Run these commands from `code` after input preparation to regenerate all experiments, including robustness draws. The original runner writes results in place. Start from a clean checkout and use only a physics cache produced by your own run. The scripts use the historical name `Arbitrage` for trading.

```bash
mkdir -p ../manuscript/figures results/figures
python run_v8.py
python check_v8_numbers.py
python v8_tables.py
python figures/v8_figures.py
python figures/m5bat.py
```

The manuscript, previous releases, transient caches, source datasets and large robustness output are omitted. The figure scripts write to the newly created figure folders. This directory also includes the two M5BAT summaries used by the plotting and number-checking scripts.

## Data attribution and rights

- L. Koltermann, M. E. Celi Cortés, S. Zurmühlen, J. van Ouwerkerk and D. U. Sauer, RWTH Aachen University, 2024. [M5BAT April 2023, V1](https://doi.org/10.18154/RWTH-2024-04895), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The M5BAT summaries aggregate the original measurements. Input preparation extracts and rescales frequency reserve data. The M5BAT-derived material retains the source attribution and license.
- A. Elessawy et al., [ISGT Europe 2025 study](https://doi.org/10.1109/ISGTEUROPE64741.2025.11305438) and [dispatch profiles](https://github.com/3ssawy/BESS-Profiles). The dispatch CSV remains with its original publisher.
- The supplied v8.1 release reserves rights to the code. No new license is granted here.
