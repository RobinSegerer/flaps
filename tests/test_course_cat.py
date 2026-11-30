import unittest
import json
from pathlib import Path
import numpy as np
from flaps_cat.calibration import calibrate

class TestCourse(unittest.TestCase):
    def setUp(self):
        self.items=json.loads((Path(__file__).resolve().parents[1]/"data/course_items_hs26_v3.json").read_text())
    def test_bank(self):
        self.assertEqual(len(self.items),110)
        self.assertEqual(len({i["item_id"] for i in self.items}),110)
        for v in range(1,11):
            self.assertEqual(sum(i["lecture"]==v for i in self.items),11)
        for i in self.items:
            self.assertEqual(set(i["options"]),set("ABCDE"))
            self.assertIn(i["correct_key"],i["options"])
            self.assertEqual(len(set(i["options"].values())),5)
        self.assertEqual({k:sum(i["correct_key"]==k for i in self.items) for k in "ABCDE"},dict.fromkeys("ABCDE",22))
    def test_legacy_bank_preserved(self):
        legacy=json.loads((Path(__file__).resolve().parents[1]/"data/course_items_hs26.json").read_text())
        self.assertEqual(len(legacy),50)
        self.assertTrue(all(set(i["options"])==set("ABCD") for i in legacy))
        self.assertFalse({i["item_id"] for i in legacy}&{i["item_id"] for i in self.items})
        previous=json.loads((Path(__file__).resolve().parents[1]/"data/course_items_hs26_v2.json").read_text())
        self.assertEqual(len(previous),90)
        self.assertTrue(all(set(i["options"])==set("ABCDE") for i in previous))
        self.assertFalse({i["item_id"] for i in previous}&{i["item_id"] for i in self.items})
        current_ids={i["item_id"] for i in self.items}
        self.assertTrue(all(i["item_id"].replace("HS26B_", "HS26C_", 1) in current_ids for i in previous))
    def test_no_data(self):
        self.assertIsNone(calibrate(self.items,[])["parameters"])
    def test_provisional_estimates_not_released(self):
        items=self.items[:5]
        rows=[{"player_id":"p","attempt_id":"a","mode":"calibration",
               "item_id":items[0]["item_id"],"correct":1}]
        fit=calibrate(items,rows,eligible_mode="calibration")
        self.assertIsNone(fit["parameters"])
        self.assertIsNotNone(fit["provisional_parameters"],fit["message"])
        self.assertIsNotNone(fit["diagnostics"][0]["beta_provisional"])
        self.assertIsNone(fit["diagnostics"][1]["beta_provisional"])
        self.assertAlmostEqual(fit["provisional_parameters"][items[1]["item_id"]],items[1]["b_value"])

    def test_feedback_exposure_excluded(self):
        item=self.items[0]
        rows=[{"player_id":"p","attempt_id":"practice","mode":"practice","item_id":item["item_id"],"correct":1},
              {"player_id":"p","attempt_id":"cal","mode":"calibration","item_id":item["item_id"],"correct":1}]
        fit=calibrate(self.items[:5],rows,eligible_mode="calibration")
        self.assertEqual(fit["diagnostics"][0]["n"],0)
        self.assertIsNone(fit["parameters"])

    def test_simulated_calibration(self):
        rng=np.random.default_rng(2026)
        items=self.items[:5]
        true=np.array([-2.,-1.,0.,1.,2.])
        rows=[]
        for j in range(600):
            theta=rng.normal()
            for k,i in enumerate(items):
                p=1/(1+np.exp(-(theta-true[k])))
                rows.append({"player_id":str(j),"attempt_id":str(j),"mode":"ranked","item_id":i["item_id"],"correct":int(rng.random()<p)})
        fit=calibrate(items,rows)
        self.assertIsNotNone(fit["parameters"],fit["message"])
        beta=np.array([fit["parameters"][i["item_id"]] for i in items])
        self.assertLess(np.max(np.abs(beta-true)),.45)
        self.assertTrue(np.all(np.diff(beta)>0))
if __name__=="__main__":
    unittest.main()
