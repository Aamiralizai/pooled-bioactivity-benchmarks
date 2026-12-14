#!/usr/bin/env python3
"""Make an OOXML package reproducible.

A .docx and a .xlsx are both zip archives, and the tools that write them
stamp the run time into docProps and into every zip entry. An unchanged
document then rebuilds to a different file, which buries a real change in
a diff of nothing but timestamps. Both are pinned here.

`fix` lets the caller rewrite one entry on the way through, which is how
make_docx.py strips the build machine's absolute paths out of the picture
descriptions pandoc writes.
"""
import re
import shutil
import zipfile

FIXED = "2026-01-01T00:00:00Z"
FIXED_ZIP = (2026, 1, 1, 0, 0, 0)

_DATES = re.compile(r">[^<]*</(dcterms:(?:created|modified))>")


def pin_dates(path, fix=None):
    """Rewrite the package with fixed timestamps, in the same entry order."""
    with zipfile.ZipFile(path) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "docProps/core.xml":
                data = _DATES.sub(lambda m: f">{FIXED}</{m.group(1)}>",
                                  data.decode("utf-8")).encode("utf-8")
            elif fix is not None:
                data = fix(info.filename, data)
            new = zipfile.ZipInfo(info.filename, date_time=FIXED_ZIP)
            new.compress_type = info.compress_type
            new.external_attr = info.external_attr
            z.writestr(new, data)
    shutil.move(tmp, path)
