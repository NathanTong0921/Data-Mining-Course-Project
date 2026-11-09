import unittest
from project.summarize_label_efficiency import curve_areas, paired_areas, timing_summary, policy_differences


class LabelEfficiencyTests(unittest.TestCase):
    def rows(self, method='Direct', offset=0):
        return [dict(dataset='sms', split_seed=20261012, seed=1, policy='random',
                     representation='tfidf', method=method, budget=b, macro_f1=s+offset)
                for b,s in zip((20,50,100,150),(.1,.2,.3,.4))]

    def test_actual_budget_spacing_not_arithmetic_average(self):
        value=curve_areas(self.rows())[0]
        self.assertAlmostEqual(value['area_f1_labels'],34.5)
        self.assertAlmostEqual(value['normalized_auc'],34.5/130)
        self.assertNotAlmostEqual(value['normalized_auc'],.25)

    def test_missing_or_duplicate_budget_rejected(self):
        for rows in (self.rows()[:-1],self.rows()+self.rows()[:1]):
            with self.assertRaises(ValueError):
                curve_areas(rows)

    def test_csv_nullable_seed_and_invalid_fraction(self):
        rows=[{**r,'seed':'1.0'} for r in self.rows()]
        self.assertEqual(curve_areas(rows)[0]['seed'],1)
        with self.assertRaises(ValueError):
            curve_areas([{**r,'seed':'1.5'} for r in self.rows()])

    def test_pairs_keep_same_seed_and_representation(self):
        rows=self.rows()+self.rows('Weak+Gold',.05)+self.rows('Repair+Gold',.15)
        pair=paired_areas(curve_areas(rows))[0]
        self.assertAlmostEqual(pair['repair_minus_weak_gold'],.1)
        self.assertAlmostEqual(pair['repair_minus_direct'],.15)
        with self.assertRaises(ValueError):
            paired_areas(curve_areas(self.rows()))

    def test_historic_timings_remain_separate(self):
        rows=[dict(dataset='sms',stage='repair',seconds=s,timing_scope=scope)
              for s,scope in ((1,'current'),(3,'current'),(20,'historic'))]
        summary=timing_summary(rows)
        self.assertEqual(len(summary),2)
        current=next(r for r in summary if r['timing_scope']=='current')
        self.assertEqual(current['total_seconds'],4)
        self.assertEqual(current['median_seconds'],2)

    def test_policy_effect_requires_matched_seed(self):
        rows=curve_areas(self.rows())
        other={**rows[0], 'policy':'direct_uncertainty', 'normalized_auc':rows[0]['normalized_auc']+.12}
        identity=('study','dataset','split_seed','seed','representation','method')
        delta=policy_differences(rows+[other], ['normalized_auc'], identity)
        self.assertAlmostEqual(delta[0]['normalized_auc_minus_random'],.12)
        with self.assertRaises(ValueError):
            policy_differences([other,{**other,'policy':'disagreement_diversity'}],['normalized_auc'],identity)


if __name__ == '__main__':
    unittest.main()
