"""Budget-boundary, acquisition and independent scoring checks for A1."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project import run_active_extension as a
from project.run_budget_v2 import train_predict_balanced
from project.query_selection import FrozenRuleSelector


class ActiveExtensionTests(unittest.TestCase):
    def fixture(self):
        ids=[f'id{i}' for i in range(80)]
        rng=np.random.default_rng(17)
        x=csr_matrix(rng.random((80,12)))
        groups=np.array(ids)
        matrix=np.column_stack([np.arange(80)%2,np.arange(80)%3==0,np.arange(80)%2]).astype(int)
        matrix[::5]=-1
        train=pd.DataFrame({'id':ids,'cid':np.arange(80),'text':[f'word text {i}' for i in range(80)]})
        return ids,x,groups,matrix,train

    def test_uncertainty_uses_only_paid_and_excludes_paid(self):
        ids,x,groups,_,_=self.fixture()
        paid=[{'position':i,'id':ids[i],'label':i%2} for i in range(20)]
        order=np.random.default_rng(1).permutation(80)
        result=a.uncertainty_choice(ids,x,groups,paid,order,1,10)
        self.assertEqual(result['record']['status'],'entropy')
        self.assertEqual(len(set(result['selected_ids'])),10)
        self.assertFalse(set(result['selected_ids'])&set(ids[:20]))
        ent=result['record']['selected_entropy']
        self.assertEqual(ent,sorted(ent,reverse=True))
        self.assertEqual(result['selected_ids'],a.uncertainty_choice(ids,x,groups,paid,order,1,10)['selected_ids'])

    def test_single_class_fallback_is_original_random_order(self):
        ids,x,groups,_,_=self.fixture()
        paid=[{'position':i,'id':ids[i],'label':0} for i in range(20)]
        order=np.random.default_rng(2).permutation(80)
        with patch.object(a,'select_c_from_paid_gold',side_effect=AssertionError('CV must not run')):
            result=a.uncertainty_choice(ids,x,groups,paid,order,2,10)
        self.assertEqual(result['selected_positions'],[int(p) for p in order if p>=20][:10])

    def test_fit_prediction_matches_frozen_base_for_all_routes(self):
        ids,x,_,matrix,_=self.fixture()
        weak=np.where((matrix!=-1).any(axis=1),np.arange(80)%2,-1)
        paid=[{'position':i,'id':ids[i],'label':(i//2)%2} for i in range(20)]
        gold={r['position']:r['label'] for r in paid}
        for method in a.METHODS:
            prediction,detail=a.fit_lr(x,x[:7],weak,paid,method,100,a.Timer({}))
            expected,_=train_predict_balanced(x,x[:7],weak,gold,method,100)
            np.testing.assert_array_equal(prediction,expected)
            self.assertEqual(detail['n_gold'],20)

    def test_shared_start_and_random_prefix_and_resume(self):
        ids,x,groups,matrix,train=self.fixture()
        truth={sid:i%2 for i,sid in enumerate(ids)}
        with tempfile.TemporaryDirectory() as tmp:
            starts=[]
            for policy in a.POLICIES:
                folder=Path(tmp)/policy
                oracle=a.PaidOracle(truth,folder/'query_ledger.jsonl',1)
                timer=a.Timer({})
                paid=a.acquire(folder,oracle,train,x,groups,matrix,np.arange(80)%2,1,policy,50,timer)
                starts.append([r['id'] for r in paid[:20]])
                self.assertEqual(len(oracle.entries),50)
                if policy=='random':
                    self.assertEqual([r['id'] for r in paid],[ids[p] for p in np.random.default_rng(1).permutation(80)[:50]])
                ledger=(folder/'query_ledger.jsonl').read_bytes()
                resumed=a.PaidOracle(truth,folder/'query_ledger.jsonl',1)
                again=a.acquire(folder,resumed,train,x,groups,matrix,np.arange(80)%2,1,policy,50,a.Timer({}))
                self.assertEqual(paid,again)
                self.assertEqual(ledger,(folder/'query_ledger.jsonl').read_bytes())
            self.assertEqual(starts,[starts[0]]*3)

    def test_reveal_after_saved_decision_and_partial_batch_recovery(self):
        ids,x,groups,matrix,train=self.fixture()
        truth={sid:i%2 for i,sid in enumerate(ids)}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            oracle=a.PaidOracle(truth,folder/'query_ledger.jsonl',1)
            real=oracle.reveal
            def fail(ids,checkpoint):
                self.assertTrue((folder/'acquisition/batch_000.json').exists())
                real(ids[:3],checkpoint)
                raise RuntimeError('simulated crash')
            with patch.object(oracle,'reveal',side_effect=fail), self.assertRaises(RuntimeError):
                a.acquire(folder,oracle,train,x,groups,matrix,np.arange(80)%2,1,'random',20,a.Timer({}))
            resumed=a.PaidOracle(truth,folder/'query_ledger.jsonl',1)
            paid=a.acquire(folder,resumed,train,x,groups,matrix,np.arange(80)%2,1,'random',20,a.Timer({}))
            self.assertEqual(len(paid),20)
            self.assertEqual(len({r['id'] for r in resumed.entries}),20)

    def test_seal_rejects_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'artifact.txt').write_text('abc')
            a.seal(folder,{'rows':[]})
            a.verify_seal(folder)
            (folder/'artifact.txt').write_text('changed')
            with self.assertRaises(ValueError):
                a.verify_seal(folder)

    def test_joint_keeps_old_choices_after_compaction(self):
        ids,x,_,matrix,train=self.fixture()
        order=np.random.default_rng(1).permutation(80)
        selector=FrozenRuleSelector(ids,x,matrix,seed=1,policy='disagreement_diversity',random_order=order)
        original=selector.select([ids[p] for p in order[:20]],10,batch_index=1)
        chosen=original['selected_ids'].copy()
        compact=a.compact_choice(original)
        self.assertEqual(compact['selected_ids'],chosen)
        self.assertIn('remaining_ids_sha256',compact['record']['candidates'])


if __name__=='__main__':
    unittest.main()
