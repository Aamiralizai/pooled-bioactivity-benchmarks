"""Fetch one capped ChEMBL panel query while preserving the last usable cache."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def fetch_panel(folder, organism, fields, labels, types, cap, page_size, request):
    target = Path(folder) / (organism.replace(" ", "_") + ".jsonl")
    with NamedTemporaryFile(mode="wb", dir=target.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        count = 0
        with pending.open("wb") as out:
            if target.exists():
                with target.open("rb") as source:
                    for line in source:
                        # A truncated record from an older cache cannot be used.
                        json.loads(line)
                        out.write(line.rstrip(b"\r\n") + b"\n")
                        count += 1
            if count >= cap:
                return count, 0
            while count < cap:
                page = request({"target_organism": organism, "standard_type__in": types,
                                "limit": min(page_size, cap-count), "offset": count, "format": "json"})
                if page is None:
                    raise RuntimeError(f"ChEMBL query failed for {organism} at offset {count}")
                records = page["activities"]
                total = int(page["page_meta"]["total_count"])
                for record in records:
                    item = {k: record.get(k) for k in fields}
                    item.update(labels)
                    out.write((json.dumps(item) + "\n").encode("ascii"))
                count += len(records)
                if count == min(total, cap):
                    break
                if not records or count > min(total, cap):
                    raise RuntimeError(f"Unexpected ChEMBL page for {organism} at offset {count}")
        pending.replace(target)
        print(f"  {organism}: {count} records", flush=True)
        return count, 0
    finally:
        pending.unlink(missing_ok=True)
