"""Harness gates must reject partial, mismatched and noisy evidence."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from mana_engine.core.runtime_spec import capabilities,resolve_spec,validate_settings
from mana.evaluation.protocol import load_protocol,validate_case,digest
from mana.evaluation.quality import score,aggregate
from mana.evaluation.compare import compare_runs,ratio_interval
from mana.evaluation.adapters import likelihood,fit_messages
from mana.evaluation.worker import run as run_worker


def protocol():
    return dict(schema_version=1,name='unit',model=dict(family='reference',format='reference',path='.',checkpoint_id='fixture',
                settings=dict(prefix_cache=False)),measurement=dict(repeats=3,warmups=1),
                cases=[dict(id='case',category='reasoning',kind='generate',performance=True,metric='exact',reference='yes')],
                suite_sha256='same',gates=dict(min_repeats=3,max_cv=.15,decode_drop=.10,ttft_increase=.15,
                read_increase=.10,read_floor_bytes=1048576,memory_increase=.10,quality_drop=0,ppl_increase=.02,
                require_token_match=True,max_idle_gpu_utilization=20,require_same_model_path=True))


def fixture(path):
    rows=[]
    for i in range(3):
        rows.append(dict(case_id='case',category='reasoning',kind='generate',phase='measured',repeat=i,status='completed',
                    messages_sha256='same',token_ids=[1,2,3],quality=dict(score=1.0),
                    process=dict(process_peak_commit_bytes=1000),
                    metrics=dict(input_tokens=100,output_tokens=3,reused_prompt_tokens=0,
                                 decode_tokens_per_second=10,ttft_ms=100,expert_read_bytes=0)))
    return dict(path=path,result=dict(status='completed',protocol=protocol(),rows=rows),weights=dict(sha256='weights'),
                supervisor=dict(status='completed'),source=dict(sha256='source'),
                environment=dict(os='test',processor='test',python='3',thread_environment={},snapshot=dict(gpus=[])))


class ProtocolTests(unittest.TestCase):
    def test_supported_backend_matrix_is_explicit(self):
        examples=[('qwen','native-pack','qwen-gguf'),('qwen','safetensors','qwen-gguf'),('deepseek','safetensors','deepseek-native'),
            ('deepseek41','gguf','deepseek41-native'),('gpt-oss','safetensors','hf-native'),
            ('minimax','safetensors','hf-native'),('mimo','safetensors','hf-native'),
            ('glm','safetensors','hf-native'),('glm','gguf','shared-gguf')]
        for family,fmt,backend in examples:
            c=capabilities(dict(family=family,format=fmt,path='test'))
            self.assertEqual(c['backend'],backend)
        with self.assertRaises(ValueError):capabilities(dict(family='unknown-family',format='safetensors',path='x'))
    def test_unsupported_switch_is_not_silently_ignored(self):
        for spec in [dict(family='glm',format='gguf',path='x',settings=dict(speculative=True)),
                     dict(family='deepseek',format='safetensors',path='x',settings=dict(context=16384))]:
            with self.assertRaises(ValueError):resolve_spec(spec,check_files=False)
    def test_invalid_fields_nan_and_duplicate_cases(self):
        with self.assertRaises(ValueError):validate_settings(dict(gpu_gib=float('nan')))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'experiment.json'
            raw=dict(schema_version=1,name='test',model=dict(family='reference',format='reference',path='.'),
                cases=[dict(id='a',category='math',messages=[dict(role='user',content='2+2')])])
            p.write_text(json.dumps(raw))
            resolved=load_protocol(p)
            self.assertEqual(resolved['model']['path'],str(Path(directory).resolve()))
            self.assertFalse(resolved['model']['settings']['prefix_cache'])
            raw['cases']*=2;p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):load_protocol(p)
            raw['cases']=raw['cases'][:1];raw['unknown']=1;p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):load_protocol(p)
    def test_scoring_references_are_not_vacuous(self):
        base=dict(id='x',category='test',messages=[dict(role='user',content='hello')])
        for metric,ref in [('contains_all',[]),('exact',[]),('number',{'value':float('inf')})]:
            with self.assertRaises(ValueError):validate_case(dict(base,metric=metric,reference=ref))
    def test_unknown_case_kind_rejected(self):
        with self.assertRaises(ValueError):validate_case(dict(id='x',category='test',kind='execute_shell'))


class QualityTests(unittest.TestCase):
    def test_strict_scores_do_not_extract_answers_from_wrong_text(self):
        self.assertEqual(score('  Paris \n','exact','paris')['score'],1)
        self.assertEqual(score('Paris or London','exact','Paris')['score'],0)
        self.assertEqual(score('391','number',{'value':391})['score'],1)
        self.assertEqual(score('The answer is 391','number',{'value':391})['score'],0)
        self.assertEqual(score('nan','number',{'value':391})['score'],0)
    def test_json_semantics_and_no_python_execution(self):
        self.assertEqual(score('{"b":2,"a":1}','json',{'a':1,'b':2})['score'],1)
        self.assertEqual(score('{"a":true}','json',{'a':1})['score'],0)
        self.assertEqual(score('__import__("os").system("cmd")','json',{})['score'],0)
    def test_token_weighted_perplexity_and_no_repeat_weighting(self):
        rows=[dict(case_id='a',phase='measured',status='completed',category='ppl',likelihood=dict(nll_sum=2,token_count=1))]*3
        rows += [dict(case_id='b',phase='measured',status='completed',category='ppl',likelihood=dict(nll_sum=3,token_count=3))]
        summary=aggregate(rows)
        self.assertAlmostEqual(summary['perplexity'],math.exp(5/4))
        self.assertEqual(summary['scored_tokens'],4)
    def test_likelihood_shift_and_reset(self):
        class Model:
            context=20
            position=0
            tokenizer=SimpleNamespace(encode=lambda text,**kwargs:SimpleNamespace(ids=[0,1,2]))
            def forward(self,ids):return np.array([[1.,2.,3.]])
            def commit(self,count):self.position+=count
        model=Model()
        result=likelihood(SimpleNamespace(family='reference',model=model),'abc')
        z=np.log(np.exp([1.,2.,3.]).sum())
        self.assertAlmostEqual(result['nll_sum'],(z-2)+(z-3))
        self.assertEqual(result['token_count'],2)
        self.assertEqual(model.position,0)
    def test_real_token_fit_does_not_truncate_question(self):
        engine=SimpleNamespace(family='reference',model=SimpleNamespace(tokenizer=SimpleNamespace(
            encode=lambda text:SimpleNamespace(ids=list(text)))))
        messages,count=fit_messages(engine,dict(messages=[dict(role='user',content='QUESTION')],
                        target_input_tokens=100,padding_text='abcdef'))
        self.assertEqual(count,100)
        self.assertTrue(messages[-1]['content'].endswith('QUESTION'))


class GateTests(unittest.TestCase):
    def pair(self):return fixture('baseline'),fixture('candidate')
    def test_identical_independent_measurements_pass(self):
        a,b=self.pair();self.assertEqual(compare_runs(a,b)['status'],'pass')
    def test_self_comparison_cannot_pass(self):
        a,_=self.pair();self.assertEqual(compare_runs(a,a)['status'],'not_comparable')
    def test_missing_failed_and_unsupported_do_not_pass(self):
        for change in ('missing','failed','unsupported'):
            a,b=self.pair()
            if change=='missing':b['result']['rows'].pop()
            else:b['result']['rows'][0]['status']=change
            self.assertEqual(compare_runs(a,b)['status'],'not_comparable')
    def test_changed_input_output_or_prefix_not_comparable(self):
        for key in ('input_tokens','output_tokens','reused_prompt_tokens'):
            a,b=self.pair();b['result']['rows'][0]['metrics'][key]+=1
            self.assertEqual(compare_runs(a,b)['status'],'not_comparable')
    def test_candidate_cannot_weaken_baseline_threshold(self):
        a,b=self.pair();b['result']['protocol']['gates']['decode_drop']=.9
        for row in b['result']['rows']:row['metrics']['decode_tokens_per_second']=5
        self.assertEqual(compare_runs(a,b)['status'],'fail')
    def test_noise_is_inconclusive(self):
        a,b=self.pair()
        for r,value in zip(b['result']['rows'],[8,10,12]):r['metrics']['decode_tokens_per_second']=value
        self.assertEqual(compare_runs(a,b)['status'],'inconclusive')
    def test_token_divergence_and_missing_ids(self):
        a,b=self.pair();b['result']['rows'][0]['token_ids']=[9]
        self.assertEqual(compare_runs(a,b,mode='executor')['status'],'fail')
        b['result']['rows'][0]['token_ids']=None
        self.assertEqual(compare_runs(a,b,mode='executor')['status'],'inconclusive')
    def test_quality_drop_is_separate_from_performance(self):
        a,b=self.pair();b['result']['rows'][0]['quality']['score']=0
        self.assertEqual(compare_runs(a,b,mode='quantization')['status'],'fail')
    def test_quantization_allows_different_weights_but_executor_does_not(self):
        a,b=self.pair();b['weights']['sha256']='other'
        self.assertEqual(compare_runs(a,b,mode='quantization')['status'],'pass')
        self.assertEqual(compare_runs(a,b,mode='executor')['status'],'not_comparable')
    def test_large_reads_and_nonfinite_metrics_rejected(self):
        a,b=self.pair()
        for r in b['result']['rows']:r['metrics']['expert_read_bytes']=2**30
        self.assertEqual(compare_runs(a,b)['status'],'fail')
        a,b=self.pair();b['result']['rows'][0]['metrics']['ttft_ms']=float('nan')
        self.assertEqual(compare_runs(a,b)['status'],'not_comparable')
    def test_automatic_allocations_must_actually_match(self):
        a,b=self.pair()
        a['result']['rows'][0]['raw_result']=dict(gpu_cache_budget_bytes=100)
        b['result']['rows'][0]['raw_result']=dict(gpu_cache_budget_bytes=101)
        self.assertEqual(compare_runs(a,b)['status'],'not_comparable')
    def test_quality_only_suite_does_not_certify_performance(self):
        a,b=self.pair()
        for r in (a,b):r['result']['protocol']['cases'][0]['performance']=False
        self.assertEqual(compare_runs(a,b)['status'],'inconclusive')
    def test_bootstrap_reproducible(self):
        self.assertEqual(ratio_interval([1,2,3],[2,4,6]),ratio_interval([1,2,3],[2,4,6]))


class WorkerTests(unittest.TestCase):
    def test_unsupported_likelihood_survives_in_result_and_nonzero_exit(self):
        p=protocol();p['model']['capabilities']=dict(likelihood=False)
        p['measurement']=dict(warmups=0,repeats=1)
        p['cases']=[dict(id='ppl',category='ppl',kind='likelihood',text='a b')]
        engine=SimpleNamespace(family='test',model=SimpleNamespace())
        with tempfile.TemporaryDirectory() as folder, patch('mana.evaluation.worker.with_engine',side_effect=lambda spec,handler:handler(engine)):
            self.assertEqual(run_worker(p,folder),2)
            r=json.loads((Path(folder)/'result.json').read_text())
            self.assertEqual(r['status'],'incomplete')
            self.assertEqual(r['rows'][0]['status'],'unsupported')


if __name__=='__main__':unittest.main()
