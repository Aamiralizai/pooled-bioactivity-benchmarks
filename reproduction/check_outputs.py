"""Check the stored-results build against the numerical summary and 42 supplementary tables."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[1]
expected = json.loads(Path(__file__).with_name("output-checks.json").read_text())
different = [name for name, digest in expected.items()
             if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
if different:
    raise SystemExit("Output checksum mismatch: " + ", ".join(different))
print(f"Verified {len(expected)} numerical and table outputs.")
