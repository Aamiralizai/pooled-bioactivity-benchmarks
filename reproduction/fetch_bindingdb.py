"""Prepare the dated BindingDB input used in the reproduction audit."""
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

URL = "https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202609_tsv.zip"
ARCHIVE_SHA = "4c04e0fec46fadab8a48465a7ac2344cf4e2b3887c6b69acc968676130b73e16"
TSV_SHA = "66bb5f955bd88d2970636764603f8c26c0e010a58b46276ac27d85656a9aa8fb"
DATA = Path(__file__).resolve().parents[1] / "m10_bindingdb/data"


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / "BindingDB_All.tsv"
    if target.exists():
        check(target, TSV_SHA)
        print(f"Verified {target.name}")
        return
    if shutil.disk_usage(DATA).free < 593578299 + 8984698089:
        raise SystemExit("The BindingDB archive and extracted TSV need 9.58 GB of free space.")
    with TemporaryDirectory(dir=DATA) as staging:
        archive = Path(staging) / "release.zip"
        with requests.get(URL, timeout=(30, 120), stream=True) as response:
            response.raise_for_status()
            with archive.open("wb") as out:
                for block in response.iter_content(1 << 20):
                    out.write(block)
        check(archive, ARCHIVE_SHA)
        with ZipFile(archive) as source:
            member, = [i for i in source.infolist() if Path(i.filename).name == target.name]
            unpacked = Path(staging) / target.name
            with source.open(member) as reader, unpacked.open("wb") as writer:
                shutil.copyfileobj(reader, writer, 8 << 20)
        check(unpacked, TSV_SHA)
        unpacked.replace(target)
    print(f"Verified and saved {target.name}")


if __name__ == "__main__":
    main()
