"""Selection semantics, privileged boundaries and portable resumable artifacts."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project import run_active_extension as active
from project import run_sampling_revision as sampling


class SamplingRevisionTests(unittest.TestCase):
    def fixture(self):
        ids=[f'id{i}' for i in range(90)]
        rng=np.random.default_rng(29)
        x=csr_matrix(rng.random((90,10)))
        predictions=np.array([-1,0,1]*30)
        frame=pd.DataFrame({'id':ids,'cid':range(90),'text':[f'example token{i} item{i%7}' for i in range(90)]})
        truth={sid:i%2 for i,sid in enumerate(ids)}
        return ids,x,predictions,frame,truth,np.arange(90)

    def temp(self):
        root = sampling.ROOT/'.test_artifacts'
        root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def test_round_robin_preserves_uncovered_and_redistributes(self):
        strata=np.array([-1,-1,-1,-1,0,1,1])
        self.assertEqual(sampling.balanced_order(strata,np.arange(7),(-1,0,1)),[0,4,5,1,6,2,3])
        self.assertEqual(sampling.balanced_order(strata,np.arange(7),(-1,0,1),[0,4]),[1,5,2,6,3])

    def test_prediction_strata_are_original_predictions_not_paid_truth(self):
        ids,x,pred,frame,truth,order=self.fixture()
        paid=[{'id':ids[i],'position':i,'label':truth[ids[i]]} for i in range(20)]
        choice=sampling.fair_choice('predicted_stratified',ids,pred,paid,order,x,np.array(ids),1,10)
        altered=[{**r,'label':1-r['label']} for r in paid]
        other=sampling.fair_choice('predicted_stratified',ids,pred,altered,order,x,np.array(ids),1,10)
        self.assertEqual(choice,other)
        self.assertEqual(choice['record']['selected_strata'],[-1,0,1,-1,0,1,-1,0,1,-1])
        self.assertNotIn('truth',inspect.signature(sampling.fair_choice).parameters)
        with self.assertRaises(ValueError):
            sampling.fair_choice('oracle_true_stratified',ids,pred,paid,order,x,np.array(ids),1,10)

    def test_main_policies_share_twenty_and_exact_fifty_unique_labels(self):
        ids,x,pred,frame,truth,_=self.fixture()
        with self.temp() as tmp:
            starts=[]
            for policy in sampling.MAIN_POLICIES:
                folder=Path(tmp)/policy
                ledger=sampling.FeedbackLedger(truth,folder/'feedback_ledger.jsonl',1,policy)
                paid=sampling.acquire_main(folder,ledger,frame,x,np.array(ids),pred,1,policy,50,sampling.Timer({}))
                self.assertEqual(len(ledger.entries),50)
                self.assertEqual(len({r['id'] for r in paid}),50)
                starts.append([r['id'] for r in paid[:20]])
                records=[sampling.read(p) for p in sorted((folder/'acquisition').glob('batch_*.json'))]
                self.assertEqual([len(r['selected_ids']) for r in records],[20,10,10,10])
                before=(folder/'feedback_ledger.jsonl').read_bytes()
                resumed=sampling.FeedbackLedger(truth,folder/'feedback_ledger.jsonl',1,policy)
                again=sampling.acquire_main(folder,resumed,frame,x,np.array(ids),pred,1,policy,50,sampling.Timer({}))
                self.assertEqual(paid,again)
                self.assertEqual(before,(folder/'feedback_ledger.jsonl').read_bytes())
            self.assertEqual(starts,[starts[0]]*3)

    def test_random_and_uncertainty_acquisition_match_frozen_active(self):
        ids,x,pred,frame,truth,_=self.fixture()
        matrix=np.column_stack([pred,pred,pred])
        with self.temp() as tmp:
            for policy in ('random','direct_uncertainty'):
                old=Path(tmp)/('old_'+policy); new=Path(tmp)/('new_'+policy)
                ledger=active.PaidOracle(truth,old/'ledger.jsonl',1)
                expected=active.acquire(old,ledger,frame,x,np.array(ids),matrix,pred,1,policy,50,active.Timer({}))
                ledger2=sampling.FeedbackLedger(truth,new/'feedback_ledger.jsonl',1,policy)
                actual=sampling.acquire_main(new,ledger2,frame,x,np.array(ids),pred,1,policy,50,sampling.Timer({}))
                self.assertEqual([r['id'] for r in expected],[r['id'] for r in actual])

    def test_crash_after_partial_reveal_keeps_record_and_no_double_charge(self):
        ids,x,pred,frame,truth,_=self.fixture()
        with self.temp() as tmp:
            folder=Path(tmp); ledger=sampling.FeedbackLedger(truth,folder/'feedback_ledger.jsonl',1,'random')
            reveal=ledger.reveal
            def crash(ids,budget):
                self.assertTrue((folder/'acquisition/batch_000.json').exists())
                reveal(ids[:3],budget)
                raise RuntimeError('interrupted')
            with patch.object(ledger,'reveal',side_effect=crash),self.assertRaises(RuntimeError):
                sampling.acquire_main(folder,ledger,frame,x,np.array(ids),pred,1,'random',20,sampling.Timer({}))
            ledger=sampling.FeedbackLedger(truth,folder/'feedback_ledger.jsonl',1,'random')
            paid=sampling.acquire_main(folder,ledger,frame,x,np.array(ids),pred,1,'random',20,sampling.Timer({}))
            self.assertEqual(len(paid),20); self.assertEqual(len(ledger.entries),20)

    def test_oracle_paper_only_reads_covered_training_truth_and_matches_author(self):
        ids,x,pred,frame,truth,order=self.fixture()
        class ReadGuard(dict):
            def __getitem__(self,key):
                if pred[ids.index(key)]==-1: raise AssertionError('Uncovered truth read')
                return super().__getitem__(key)
        plan=sampling.build_oracle_plan('oracle_paper_feedback',ids,pred,ReadGuard(truth),order,3)
        self.assertEqual(plan['truth_inspected_count'],60)
        choice=sampling.oracle_feedback(plan,ids,50)
        correct=np.flatnonzero((pred!=-1)&(pred==np.array([truth[s] for s in ids])))
        wrong=np.flatnonzero((pred!=-1)&(pred!=np.array([truth[s] for s in ids])))
        expected=pd.Series(correct).sample(n=25,random_state=3).tolist()+pd.Series(wrong).sample(n=25,random_state=3).tolist()
        self.assertEqual(choice['selected_positions'],expected)
        small=sampling.oracle_feedback(plan,ids,20)['selected_ids']
        self.assertTrue(set(small)<set(choice['selected_ids']))
        with self.assertRaises(ValueError): sampling.oracle_feedback(plan,ids,100)

    def test_oracles_have_no_cold_start_and_full_inspection_cost(self):
        ids,x,pred,frame,truth,order=self.fixture()
        with self.temp() as tmp:
            for policy,cost in [('oracle_true_stratified',90),('oracle_paper_feedback',60)]:
                plan=sampling.build_oracle_plan(policy,ids,pred,truth,order,1)
                folder=Path(tmp)/policy
                ledger=sampling.FeedbackLedger(truth,folder/'feedback_ledger.jsonl',1,policy,plan['truth_inspected_count'])
                first=sampling.acquire_oracle(folder,ledger,plan,frame,20)
                paid=sampling.acquire_oracle(folder,ledger,plan,frame,50)
                self.assertEqual(len(paid),50);self.assertEqual(len(ledger.entries),50)
                self.assertTrue(set(r['id'] for r in first)<set(r['id'] for r in paid))
                fields=sampling.information_fields(policy,50,plan)
                self.assertEqual(fields['query_count'],cost);self.assertIsNone(fields['paid_budget'])
                self.assertFalse(fields['fair_query_budget']);self.assertEqual(fields['comparison_regime'],'oracle_diagnostic')

    def test_raw_worker_evidence_untouched_and_portable_outer_record(self):
        with self.temp() as tmp:
            folder=Path(tmp)/'repair';(folder/'worker').mkdir(parents=True)
            command=['C:/external/python.exe','-m','project.repair_worker','--payload',str(folder/'payload.pkl'),'--output',str(folder/'worker')]
            raw={'status':'repaired','manifest':str(folder/'manifest.json'),'worker':{'command':command}}
            sampling.save_json(folder/'diagnostics.json',raw)
            sampling.save_json(folder/'worker/watchdog.json',raw['worker'])
            before=(folder/'diagnostics.json').read_bytes(),(folder/'worker/watchdog.json').read_bytes()
            portable=sampling.normalize_new_repair(folder,raw)
            self.assertEqual(before,((folder/'diagnostics.json').read_bytes(),(folder/'worker/watchdog.json').read_bytes()))
            self.assertNotIn('command',portable['worker'])
            self.assertEqual(portable['worker']['executed_command_sha256'],sampling.value_sha(command))
            self.assertFalse(Path(portable['manifest']).is_absolute())
            sampling.seal(folder,{'rows':[]});sampling.verify_seal(folder)
            (folder/'diagnostics.json').write_text('{}')
            with self.assertRaises(ValueError):sampling.verify_seal(folder)

    def test_fresh_run_all_policies_resume_and_independent_audit_with_stub_models(self):
        ids,x,pred,frame,truth,_=self.fixture()
        data=frame.assign(label=[truth[s] for s in ids])
        def rules(_): return None
        def apply(_,part):
            p=np.array([pred[ids.index(s)] for s in part.id]);return np.column_stack([p,p,p])
        def repair(dataset,queried,**kw):
            kw['output'].mkdir(parents=True);return None,{'status':'repaired','worker':None}
        def snorkel(matrix,test_matrix,timer,method): return matrix[:,0],test_matrix[:,0]
        def lr(x_train,x_test,weak,paid,method,c,timer):
            return np.zeros(x_test.shape[0],dtype=int),{'C':c,'paid_ids_sha256':sampling.value_sha([r['id'] for r in paid])}
        with self.temp() as tmp:
            folder=Path(tmp);source=folder/'source.csv';data.to_csv(source,index=False)
            args=argparse.Namespace(dataset='sms',data=source,output=folder/'output',seeds=[1],budgets=[20],policies=list(sampling.POLICIES),resume=False)
            with patch.object(sampling.base,'validate_data_manifest',return_value={}),patch.object(sampling,'load_data',return_value=(data,{})),\
                 patch.object(sampling,'feature_frame',side_effect=lambda df:df[['id','cid','text']].copy()),\
                 patch.object(sampling,'partition_indices',return_value=(np.arange(80),np.arange(80,90),[], 'fixture')) ,\
                 patch.object(sampling,'build_rules',side_effect=rules),patch.object(sampling,'apply_rules',side_effect=apply),\
                 patch.object(sampling,'repair_in_worker',side_effect=repair),patch.object(active,'fit_snorkel',side_effect=snorkel),\
                 patch.object(active,'fit_lr',side_effect=lr),patch.object(sampling,'select_c_from_paid_gold',return_value={'selected_C':100}):
                rows=sampling.run(args);self.assertEqual(len(rows),22)
                args.resume=True;args.seeds=[1,2]
                rows=sampling.run(args);self.assertEqual(len(rows),42)
                audit=sampling.verify(args.output,args.data);self.assertEqual(audit['cells'],10)
                args.seeds=[1]
                with self.assertRaises(ValueError):sampling.run(args)
                # Independent verification must reject a changed input even when a loader is stubbed.
                source.write_text('changed')
                with self.assertRaises(ValueError):sampling.verify(args.output,args.data)


if __name__=='__main__':
    unittest.main()
