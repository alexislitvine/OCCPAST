import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from histocc import scheme_names as sn
from histocc.pst2_lookup import PST2Lookup


class LocalizedScheme(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "names.csv"
        self.lookup = PST2Lookup.from_mapping({
            f"00000000-0000-4000-8000-{i:012d}": {"code": f"{i},0,0,0,0,0,0,0", "name": n}
            for i,n in enumerate(["Miner", "Tailor"], 1)
        })
        self.labels = {r.machine_code:r.index for r in self.lookup.records}
        self.rows = [[lang,r.uuid,r.exact_code,
                      r.name if lang == "en" else lang + " " + r.name,"candidate"]
                     for lang in sorted(sn.LANGS) for r in self.lookup.records]

    def run_rows(self):
        with self.path.open("w",newline="",encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow("lang uuid code name status".split())
            w.writerows(self.rows)
        known = {("fr","fr miner"):{"wrong"}}
        with patch.object(sn,"LOCALIZED_SHA",hashlib.sha256(self.path.read_bytes()).hexdigest()):
            return list(sn.localized_rows(self.path,self.lookup,known,{("cy","nl tailor")},self.labels))

    def test_native_names_and_guards(self):
        self.rows[0][-1] = "check_script"
        for row in self.rows:
            if row[0] == "it":
                row[3] = "ambiguous"
        results = {(lang,r.name):decision for r,lang,decision in self.run_rows()}
        self.assertEqual(results["nl","nl Tailor"],"heldout")
        self.assertEqual(results["fr","fr Miner"],"label_conflict")
        self.assertEqual(results["it","ambiguous"],"ambiguous_name")
        self.assertEqual(results["de","de Miner"],"added")
        self.assertEqual(results["da","da Miner"],"withheld_check_script")
        self.assertNotIn(("de","Miner"),results)
        self.assertNotIn(("cy","Miner"),results)
        with self.assertRaisesRegex(ValueError,"Unpinned"):
            list(sn.localized_rows(self.path,self.lookup,{},set(),{}))

    def test_incomplete(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            self.run_rows()

    def test_retired_code(self):
        self.rows[0][2] = "TBD"
        with self.assertRaisesRegex(ValueError,"Inconsistent"):
            self.run_rows()
