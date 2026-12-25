import unittest,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from data import load_data,FEATURES,profile_groups
from train import portable_predict
class ProjectTests(unittest.TestCase):
    def test_source(self):
        d,q=load_data()
        self.assertEqual(d.shape,(3150,14))
        self.assertEqual(int(d.churn.sum()),495)
        self.assertEqual(q["identical_rows"],300)
        self.assertEqual(q["null_cells"],0)
        self.assertEqual(len(set(profile_groups(d))),2806)
    def test_model(self):
        r=json.loads((ROOT/"outputs/model_results.json").read_text())
        d,_=load_data()
        p=pd.read_csv(ROOT/"outputs/heldout_predictions.csv")
        ix=p.record_number.to_numpy()-1
        g=profile_groups(d)
        self.assertFalse(set(g[ix]) & set(g[np.setdiff1d(np.arange(len(d)),ix)]))
        self.assertEqual(r["test_n"],len(ix))
        self.assertEqual(r["test_positive"],int(p.actual_churn.sum()))
        self.assertTrue(np.array_equal(d.churn.iloc[ix].to_numpy(),p.actual_churn.to_numpy()))
        fixture=r["test_fixture"]
        self.assertAlmostEqual(portable_predict(r["model"],np.asarray(fixture["features"])),fixture["probability"],places=7)
        probs=np.asarray(r["predictions"][r["winner"]])
        self.assertTrue(np.all((0<=probs)&(probs<=1)))
        y=np.asarray(r["labels"])
        from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
        result=next(m for m in r["metrics"] if m["model"]==r["winner"])
        self.assertAlmostEqual(roc_auc_score(y,probs),result["auc"],places=6)
        self.assertAlmostEqual(average_precision_score(y,probs),result["ap"],places=6)
        self.assertEqual(confusion_matrix(y,probs>=.5,labels=[0,1]).tolist(),result["matrix"])
    def test_sql(self):
        self.assertEqual(len(list((ROOT/"outputs/sql").glob("*.csv"))),12)
        t=pd.read_csv(ROOT/"outputs/sql/01_overview.csv").iloc[0]
        self.assertEqual(t.records,3150)
        self.assertEqual(t.churned,495)
        self.assertAlmostEqual(t.churn_rate_pct,15.71)
if __name__=="__main__": unittest.main()
