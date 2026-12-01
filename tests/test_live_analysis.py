import unittest
from flaps_cat.calibration import select_first_responses
from flaps_cat.live_analysis import aggregate


class TestLiveAnalysis(unittest.TestCase):
    def setUp(self):
        self.items=[{"item_id":"I1","lecture":1,"b_value":0.0}]

    def row(self,j,correct,option,mode="calibration"):
        return {"player_id":f"P{j}","attempt_id":f"A{j}","item_id":"I1",
                "correct":correct,"selected_key":option,"mode":mode}

    def test_small_cells_suppressed(self):
        rows=[self.row(j,1,"A") for j in range(9)]
        result=aggregate(self.items,rows)[0]
        for key in ("n","p","p_lo","p_hi","rit","distractors","beta_provisional"):
            self.assertIsNone(result[key])
        self.assertNotIn("player_id",result)
        self.assertNotIn("attempt_id",result)

    def test_aggregate_and_distractor_order(self):
        rows=[self.row(j,int(j<10),"A" if j<10 else "B" if j<16 else "E")
              for j in range(20)]
        result=aggregate(self.items,rows)[0]
        self.assertEqual(result["n"],20)
        self.assertAlmostEqual(result["p"],.5)
        self.assertLess(result["p_lo"],.5)
        self.assertGreater(result["p_hi"],.5)
        self.assertEqual(result["distractors"],[6,4,0,0])

    def test_sparse_distractor_cells_not_released(self):
        rows=[self.row(j,int(j<10),"A" if j<10 else "B" if j<19 else "E")
              for j in range(20)]
        self.assertIsNone(aggregate(self.items,rows)[0]["distractors"])

    def test_prior_exposure_and_first_attempt(self):
        rows=[self.row(1,1,"A","practice"),self.row(1,1,"A"),
              self.row(2,0,"B"),self.row(2,1,"A")]
        result=select_first_responses(self.items,rows,"calibration")
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["player_id"],"P2")
        self.assertEqual(result[0]["correct"],0)
        first=select_first_responses(self.items,rows,"first")
        self.assertEqual(len(first),2)


if __name__=="__main__":
    unittest.main()
