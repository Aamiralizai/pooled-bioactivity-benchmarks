"""Regression checks for interrupted, multipage and zero-result ChEMBL batches."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


fungal = module("fungal", "src/01_download.py")
human = module("human", "m2_selectivity/src/m2_01_download.py")


def page(ids, total):
    return {"activities": [{"molecule_chembl_id": i} for i in ids],
            "page_meta": {"total_count": total}}


panel = module("panel", "m4_bacteria/src/panel_download.py")


class DownloadRecovery(unittest.TestCase):
    def test_panel_resumes_from_a_short_page_without_truncating_it(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "Example.jsonl"
            path.write_bytes(b'{"molecule_chembl_id":"CHEMBL1"}\n')
            args = (d, "Example", ["molecule_chembl_id"], {"clade":"group"}, "MIC", 3, 2)
            with self.assertRaises(RuntimeError):
                panel.fetch_panel(*args, lambda q: None)
            self.assertEqual(path.read_bytes(), b'{"molecule_chembl_id":"CHEMBL1"}\n')
            def tail(query):
                self.assertEqual(query["offset"], 1)
                return page(["CHEMBL2","CHEMBL3"],3)
            self.assertEqual(panel.fetch_panel(*args, tail), (3,0))
            self.assertEqual(len(path.read_text().splitlines()),3)

    def test_partial_fungal_page_is_not_cached(self):
        with TemporaryDirectory() as d, patch.object(fungal, "OUT", d):
            with patch.object(fungal, "get", side_effect=[page(["CHEMBL2"], 2), page([], 2)]):
                with self.assertRaises(RuntimeError):
                    fungal.fetch("Example")
            self.assertEqual(list(Path(d).iterdir()), [])
            with patch.object(fungal, "get", return_value=page(["CHEMBL2","CHEMBL1","CHEMBL2"], 3)):
                fungal.fetch("Example")
            with patch.object(fungal, "ORGANISMS", ["Example"]):
                fungal.write_molecule_ids()
            self.assertEqual((Path(d)/"antifungal_molids.txt").read_bytes(), b"CHEMBL1\nCHEMBL2\n")

    def test_retry_preserves_prior_output_and_caches_empty_batches(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            ids, output = d / "ids.txt", d / "human_tox.jsonl"
            ids.write_text("CHEMBL1\nCHEMBL2\n")
            output.write_bytes(b"previous\n")
            with patch.multiple(human, OUT=directory, IDS=ids, DEST=output, BATCH=1):
                with patch.object(human, "get", side_effect=[page([],0), page(["CHEMBL2"],2), RuntimeError("offline")]):
                    with self.assertRaises(RuntimeError):
                        human.main()
                self.assertEqual(output.read_bytes(), b"previous\n")
                with patch.object(human, "get", side_effect=[page(["CHEMBL2"],2),page(["CHEMBL2"],2)]) as api:
                    human.main()
                self.assertEqual([c.args[0]["offset"] for c in api.call_args_list],[0,1])
                self.assertEqual([json.loads(l)["_batch"] for l in output.read_bytes().splitlines()],[1,1])
                with patch.object(human, "get", side_effect=AssertionError("cached batch was fetched")):
                    human.main()


if __name__ == "__main__":
    unittest.main()
