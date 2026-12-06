# DTINSURE analysis pipeline

Recovered Python implementation of the earlier digital-twin-informed insurance analysis of the 18 Nusa Penida PV inverters. The scientific modules are supplied unchanged, with a repository-aware reproduction runner.

## Version scope

This snapshot contains thermal calibration and monitoring, damage and annual-profile reconstruction, insurance pricing, parameter and structural uncertainty, operating counterfactuals, and sparse-claims benchmarks. It is the earlier recovered revision. The implementation of the latest owner-insurer joint-investment and competition results in **Who Captures the Value of a Digital Twin?** has not been verified in this snapshot. This folder should not be described as a complete reproduction package for that newer manuscript.

`SOURCE_MANIFEST.json` records SHA-256 hashes of the unchanged source modules and checksums of the 18 input archives. The fixed base seed is `20260930`.

## Run

Use Python 3.12. From the repository root:

```bash
cd dtinsure_pipeline
python -m pip install -r requirements.txt
python run_reproduction.py --check-inputs
python run_reproduction.py --quick
```

For the full 2,000-scenario analysis and 400 claims replications:

```bash
python run_reproduction.py
```

The quick run uses 200 parameter draws and 40 claims replications. It checks execution and does not reproduce the full-run summaries. The first run rebuilds the missing rainflow and reconstructed-year caches and therefore takes longer. Existing physical-profile caches are reused; `--rebuild-profiles` rebuilds them explicitly.

The runner detects `1.gz` through `18.gz` at the repository root. To use another copy, pass `--raw-dir /path/to/archives` or set `DTINSURE_RAW`. Each scientific module can also be run separately with `DTINSURE_RAW` set.

## Inputs and provenance

- **Inverter exports:** the existing, unchanged `1.gz` through `18.gz` files at the SCADA_DATA repository root. They are not duplicated in this folder.
- **Site O&M log:** `analysis/data/site/Data_Gangguan.xlsx` is an additional local input for `stage5_site.py`. The workbook is not included in this code snapshot. If it is absent, the runner explicitly skips the site-log audit and does not generate a fresh `site.json`. The other stages still use the published event-summary assumptions in `config.py`; they do not reconstruct the workbook or the underlying BASE-PV analysis.
- **NIST diagnostics:** `analysis/reference/nist/` contains the archived `nist.json`, `nist_windows.csv` and `nist_recon.csv` used by the figures. The runner copies these to `analysis/out/` only when no corresponding result exists. Reusing these files is not a fresh NIST validation run.
- **NIST raw data:** the existing `NIST_PV_2015_2018/raw/` directory in this repository. Dataset DOI: <https://doi.org/10.18434/M3S67G>.
- **Companion production-loss estimates:** summary inputs in `config.py`; the separate long-term plant-SCADA analysis is not implemented here.

To recompute the NIST diagnostics from the repository data, from this folder:

```bash
DTINSURE_RAW=.. python analysis/src/stage1c_nist.py
```

## Main implementation files

| File in `analysis/src/` | Role |
| --- | --- |
| `config.py` | Central assumptions and uncertainty distributions |
| `scada.py`, `thermal.py`, `stage1_thermal.py` | Ingestion, thermal model and chronological validation |
| `stage1d_online_monitor.py` | Sequential replay using the initial 14 days for calibration |
| `mission.py`, `stage2_mission.py`, `stage2b_annual.py` | Relative damage and reconstructed-year profiles |
| `reliability.py`, `insurance.py`, `pipeline.py` | Virtual age, failure counts, insured losses and portfolio construction |
| `stage4_psa.py` | Parameter uncertainty |
| `stage5_site.py` | Optional audit and calibration using the additional O&M workbook |
| `stage7_dynamic.py`, `stage9_reference.py` | Structural uncertainty, credibility, operating counterfactuals and reference sensitivity |
| `stage10_claims_benchmarks.py` | Paired Poisson GLMs fitted to simulated claims |
| `export_submission_tables.py`, `figures_v2.py`, `figure_claims.py` | Tables and figures |

Additional historical and exploratory scripts are retained under `analysis/src/`. The runner lists the stages used for this recovered revision.

## Outputs

The runner writes numerical results and stage logs to `analysis/out/`, figures to `analysis/figures_v2/`, and LaTeX table fragments to `paper/`. Re-running stages overwrites corresponding local outputs. Large generated caches, figures and the additional O&M workbook are ignored by Git.

The synthetic 500-unit portfolio is generated from the measured fleet. It is not an independent field dataset. The alternative-process experiments distinguish GLMs fitted to known expected losses from GLMs fitted to simulated claims.
