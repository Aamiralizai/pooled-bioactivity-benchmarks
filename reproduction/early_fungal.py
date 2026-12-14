"""Refit the historical eight-repeat weight sweep and ten-repeat ablation."""
import os
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("outdir", type=Path, nargs="?", help="New output directory (default: install the three results in this checkout)")
    target = cli.parse_args().outdir
    out = target.resolve() if target else ROOT
    raw = ROOT / "data/raw"
    if len(list(raw.glob("*.jsonl"))) != 6:
        raise SystemExit("Prepare the six fungal activity downloads first.")
    if target:
        out.mkdir(parents=True, exist_ok=False)
        (out / "results").mkdir()
    with TemporaryDirectory(dir=out) as scratch:
        work = Path(scratch)
        (work / "src").mkdir()
        (work / "results").mkdir()
        (work / "data").mkdir()
        (work / "data/raw").symlink_to(raw, target_is_directory=True)
        experiments = [
            ("02_prepare.py", ["--early-endpoints"], {}),
            ("03_features.py", [], {}),
            ("07_weight_sweep.py", [], {"SWEEP_REPEATS":"8", "WEIGHTS":"1,5,25,100,400"}),
            ("06_ablation.py", [], {"ABL_REPEATS":"10"}),
        ]
        for name, args, settings in experiments:
            script = work / "src" / name
            shutil.copyfile(ROOT / "src" / name, script)
            subprocess.run([sys.executable, str(script), *args], cwd=work,
                           env={**os.environ, **settings}, check=True)
        for source, dest in [("weight_sweep.csv", "weight_sweep_5w.csv"),
                             ("ablation_pools.csv", "ablation_pools.csv"),
                             ("ablation_summary.csv", "ablation_summary.csv")]:
            (work / "results" / source).replace(out / "results" / dest)


if __name__ == "__main__":
    main()
