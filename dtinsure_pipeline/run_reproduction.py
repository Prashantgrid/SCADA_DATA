"""Run the recovered DTINSURE analysis using the SCADA_DATA repository inputs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, help="Directory containing 1.gz through 18.gz; defaults to the repository root or DTINSURE_RAW.")
    parser.add_argument("--rebuild-profiles", action="store_true", help="Rebuild rainflow and annual-profile caches even when they exist.")
    parser.add_argument("--quick", action="store_true", help="Use 200 parameter draws and 40 claims replications; does not reproduce full-run summaries.")
    parser.add_argument("--check-inputs", action="store_true", help="Check input paths and print the stage plan without running calculations.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    analysis = root / "analysis"
    out = analysis / "out"
    supplied = args.raw_dir or os.environ.get("DTINSURE_RAW")
    if supplied:
        raw = Path(supplied).expanduser().resolve()
    else:
        candidates = [root.parent, analysis / "data" / "raw"]
        raw = next((p for p in candidates if all((p / f"{i}.gz").is_file() for i in range(1, 19))), candidates[0])
    missing = [f"{i}.gz" for i in range(1, 19) if not (raw / f"{i}.gz").is_file()]
    if missing:
        parser.error(f"Missing inverter archives under {raw}: {', '.join(missing)}. Use --raw-dir PATH or a checkout of SCADA_DATA.")

    site_log = analysis / "data" / "site" / "Data_Gangguan.xlsx"
    rebuild = args.rebuild_profiles or not all((out / name).is_file() for name in ("mission_profiles.pkl", "annual_profiles.pkl"))
    stages = [("stage1_thermal.py", []), ("stage1b_monitor.py", []),
              ("stage1d_online_monitor.py", []), ("check_rolling_validation.py", [])]
    if rebuild:
        stages += [("stage2_mission.py", []), ("stage2b_annual.py", [])]
    stages += [("stage3_central.py", []), ("stage4_psa.py", ["200" if args.quick else "2000"])]
    if site_log.is_file():
        stages.append(("stage5_site.py", []))
    stages += [
        ("stage7_dynamic.py", []), ("stage8_posthoc.py", []), ("stage9_reference.py", []),
        ("stage10_claims_benchmarks.py", ["40" if args.quick else "400"]),
        ("export_submission_tables.py", []),
        ("figures_v2.py", ["twin", "condition", "results", "change", "paramalloc", "monitor", "stress", "seasons", "rates", "psa"]),
        ("figure_claims.py", []),
    ]

    print(f"Inverter archives: {raw} (18/18 present)", flush=True)
    print(f"Physical-profile caches: {'rebuild' if rebuild else 'reuse'}", flush=True)
    if not site_log.is_file():
        print("Site-log audit: SKIPPED; provide analysis/data/site/Data_Gangguan.xlsx to run stage5_site.py. No site-audit result will be generated.", flush=True)
    print("NIST figures use the archived diagnostics in analysis/reference/nist; the NIST raw-data stage is a separate command.", flush=True)
    if args.check_inputs:
        for script, options in stages:
            print("Planned:", script, *options)
        return 0

    out.mkdir(parents=True, exist_ok=True)
    for archived in (analysis / "reference" / "nist").iterdir():
        target = out / archived.name
        if not target.exists():
            shutil.copy2(archived, target)
    env = os.environ.copy()
    env["DTINSURE_RAW"] = str(raw)
    env.setdefault("MPLBACKEND", "Agg")
    for script, options in stages:
        started = time.monotonic()
        log_path = out / ("run_" + script.replace(".py", ".log"))
        with log_path.open("w") as stream:
            result = subprocess.run([sys.executable, str(analysis / "src" / script), *options],
                                    cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
        print(f"{script}: exit {result.returncode}; {time.monotonic() - started:.1f} s", flush=True)
        if result.returncode:
            print(log_path.read_text(errors="replace")[-6000:], file=sys.stderr)
            return result.returncode
    print("Results: analysis/out; figures: analysis/figures_v2; generated LaTeX tables: paper/.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
