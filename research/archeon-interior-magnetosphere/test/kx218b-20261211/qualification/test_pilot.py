import json
from pathlib import Path
import sys
import unittest

import numpy as np
from orbit_pilot import PAIRS, distances, new_sim

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/"results"/"orbit-pilot-v1"
sys.path.insert(0,str(ROOT/"ml_fork"))
from predict_hill import predict
from features import features as legacy_features, rows as legacy_rows


def config(row):
    mass = np.asarray(row["mass"])
    sim = new_sim(mass,row["cartesian"])
    bodies = []
    for i,p in enumerate(list(sim.particles)[1:]):
        o = p.orbit(primary=sim.particles[0])
        bodies.append(dict(id=str(i+1),mass_msun=p.m,a_au=o.a,e=o.e,inc_rad=o.inc,
                           omega_rad=o.omega,node_rad=o.Omega,M_rad=o.M))
    return dict(star_mass_msun=1.,bodies=bodies)


class PilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(s) for s in (RESULT/"extension.jsonl").read_text().splitlines()]
        cls.pred = json.loads((RESULT/"hill-holdout.json").read_text())

    def test_reloaded_public_predictor(self):
        for fam in ("original","giant_rock","giant_giant","asteroid_planet"):
            row=next(r for r in self.rows if r["family"]==fam and str(r["id"]) in self.pred)
            request=config(row)
            request["bodies"].reverse()
            got=predict(request,RESULT/"hill.pt")
            self.assertEqual(got["status"],"pilot_prediction")
            expected=self.pred[str(row["id"])]["transfer"]
            np.testing.assert_allclose(got["cumulative_hill_probability"],expected["cumulative"],atol=3e-5)
            np.testing.assert_allclose([p["probability"] for p in got["pair_given_entry"]],
                                       expected["pair_probabilities"],atol=3e-5)
            self.assertTrue(np.all(np.diff(got["cumulative_hill_probability"])>=0))

    def test_observation_window_and_domain(self):
        for event,label in (("inside_at_birth","inside_hill_at_birth"),("hill_entry","hill_entry_in_context")):
            row=next(r for r in self.rows if r["event"]==event and r["observed_periods"]<1)
            self.assertEqual(predict(config(row),RESULT/"hill.pt")["status"],label)
        example=json.loads((ROOT/"qualification"/"example-trio.json").read_text())
        example["bodies"][-1]["a_au"]*=3
        self.assertEqual(predict(example,RESULT/"hill.pt")["status"],"outside_pilot_domain")

    def test_small_body_encoding(self):
        row=next(r for r in self.rows if 1e-20 in r["mass"])
        sim=new_sim(row["mass"],row["cartesian"])
        x,_=legacy_features(legacy_rows(sim),1.,sim.G)
        self.assertEqual(x[0],-20.)

    def test_labels_and_publisher_masks(self):
        self.assertEqual(len(self.rows),2000)
        for r in self.rows:
            if r["mask"]["pair"]:
                pair = PAIRS.tolist().index(r["pair"])
                j,k=r["pair"]
                radius=r["birth_hill"][j-1]+r["birth_hill"][k-1]
                self.assertAlmostEqual(distances(np.asarray(r["final_state"]))[pair]/radius,1.,places=8)
            self.assertFalse(r["mask"]["fragments"] or r["mask"]["disruption"])
        raw=json.loads((RESULT/"coverage.json").read_text())["material_source"]
        self.assertEqual(raw["rows"],1250)
        self.assertGreater(len(raw["rejected_by_phase"]["end"]),0)


if __name__=="__main__":
    unittest.main()
