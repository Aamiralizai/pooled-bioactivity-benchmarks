"""Rebuild both recorded M5 panel configurations under a new output directory."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def fit(out):
    expected_inputs = {"data/raw": 6, "m4_bacteria/data": 20}
    for folder, count in expected_inputs.items():
        if len(list((ROOT / folder).glob("*.jsonl"))) != count:
            raise SystemExit("Install the source snapshot before replaying the panel.")
    for folder in expected_inputs:
        dest = out / folder
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(ROOT / folder, target_is_directory=True)
    module = out / "m5_crosskingdom"
    shutil.copytree(ROOT / "m5_crosskingdom/src", module / "src")
    (module / "results").mkdir()
    steps = [
        ("m5_01_unify.py", ["--early-panel"], {}),
        ("m5_02_transfer.py", [], {"M5_REPEATS":"6", "PER_CLADE":"2", "N_POOL":"3000"}),
        ("m5_03_applicability.py", [], {}),
        ("m5_02_transfer.py", [], {"M5_REPEATS":"4", "PER_CLADE":"4", "N_POOL":"2500"}),
        ("m5_04_disjoint.py", ["--include-sampling-cap"], {"REPS":"6"}),
        ("m5_05_campaign.py", [], {}),
        ("m5_06_sensitivity.py", [], {}),
    ]
    for name, args, settings in steps:
        subprocess.run([sys.executable, str(module / "src" / name), *args],
                       cwd=out, env={**os.environ, "N_TARGET":"300", **settings}, check=True)


def main():
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("outdir", type=Path, nargs="?",
                     help="New directory for the historical fits (default: install results in this checkout)")
    target = cli.parse_args().outdir
    if target:
        out = target.resolve()
        out.mkdir(parents=True, exist_ok=False)
        fit(out)
        return
    with TemporaryDirectory(dir=ROOT) as scratch:
        out = Path(scratch)
        fit(out)
        for path in (out / "m5_crosskingdom/results").iterdir():
            path.replace(ROOT / "m5_crosskingdom/results" / path.name)


if __name__ == "__main__":
    main()
