"""Install the audited source-data snapshot into a clean working checkout."""
import argparse
import errno
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("source-inputs.json")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    asset = parser.parse_args().asset
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    files = manifest["files"]
    if checksum(asset) != manifest["asset_sha256"]:
        raise SystemExit("Source asset checksum differs from source-inputs.json")
    for pattern in ("data/raw/*.jsonl", "m4_bacteria/data/*.jsonl",
                    "m3_transcriptome/data/metadata/*series_matrix.txt.gz"):
        extras = [p for p in ROOT.glob(pattern) if p.relative_to(ROOT).as_posix() not in files]
        if extras:
            raise SystemExit(f"Unexpected input {extras[0]}. Run the snapshot in a clean checkout.")
    with TemporaryDirectory(dir=ROOT) as staging, ZipFile(asset) as archive:
        names = archive.namelist()
        if sorted(names) != sorted(files):
            raise SystemExit("Snapshot file list differs from the release manifest")
        pending = []
        for name, metadata in files.items():
            target = ROOT / name
            if not target.resolve().is_relative_to(ROOT):
                raise SystemExit(f"Input path points outside the checkout: {name}")
            if target.exists():
                if checksum(target) != metadata["sha256"]:
                    raise SystemExit(f"Existing input differs: {name}. Use a clean checkout.")
                continue
            temp = Path(staging) / name
            temp.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as reader, temp.open("xb") as writer:
                shutil.copyfileobj(reader, writer, 1 << 20)
            if temp.stat().st_size != metadata["bytes"] or checksum(temp) != metadata["sha256"]:
                raise SystemExit(f"Snapshot verification failed: {name}")
            pending.append((temp, target))
        for temp, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation keeps concurrent or existing inputs intact.
            # Each prepared file is on the same filesystem as its destination.
            try:
                target.hardlink_to(temp)
            except OSError as exc:
                if isinstance(exc, FileExistsError):
                    if checksum(target) != files[target.relative_to(ROOT).as_posix()]["sha256"]:
                        raise
                elif exc.errno in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EACCES, errno.EINVAL):
                    # FAT/exFAT cannot create hard links. The staged bytes
                    # are already verified and both paths are on one volume.
                    if target.exists():
                        if checksum(target) != files[target.relative_to(ROOT).as_posix()]["sha256"]:
                            raise
                    else:
                        temp.rename(target)
                else:
                    raise
    print(f"Verified {len(files)} source input files")


if __name__ == "__main__":
    main()
