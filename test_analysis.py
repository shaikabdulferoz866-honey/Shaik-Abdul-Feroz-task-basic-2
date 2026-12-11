import unittest
import numpy as np
import pandas as pd
from analysis import make_dataset, clean_data, iqr_flags, FEATURES

class EDATests(unittest.TestCase):
    def setUp(self): self.df=make_dataset()
    def test_dataset_shape(self): self.assertEqual(self.df.shape,(150,5))
    def test_balance(self): self.assertEqual(self.df.species.value_counts().tolist(),[50,50,50])
    def test_missing_column(self):
        with self.assertRaises(ValueError): clean_data(self.df.drop(columns='species'))
    def test_invalid_values(self):
        self.df.loc[0,'petal_length']=np.nan
        self.df.loc[1,'petal_length']=-1
        self.df.loc[2,'petal_length']=np.inf
        self.df.loc[3,'species']='unknown'
        df,log=clean_data(self.df); self.assertEqual(len(df),146); self.assertEqual(log['invalid_rows_removed'],4)
    def test_duplicate_policy(self):
        df,log=clean_data(self.df); self.assertEqual(len(df),150); self.assertEqual(log['identical_rows_after_first'],1); self.assertEqual(len(df.drop_duplicates()),149)
    def test_iqr(self):
        flags,bounds=iqr_flags(self.df); self.assertEqual(int(flags.any(axis=1).sum()),4); self.assertEqual(int(bounds.loc['sepal_width','flagged']),4)
    def test_correlation(self): self.assertAlmostEqual(self.df[FEATURES].corr().loc['petal_length','petal_width'],0.9628654314,places=8)
    def test_case_normalization(self):
        self.df.loc[0,'species']=' SETOSA '; df,_=clean_data(self.df); self.assertEqual(df.loc[0,'species'],'setosa')

if __name__=='__main__': unittest.main()
