"""Synthetic regression checks; no model downloads or GPU required."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import dataclass,replace
from financebench_rag.hybrid import lexical_tokens,reciprocal_rank_fusion
from financebench_rag.common import write_json
from financebench_rag.hybrid_report import report

@dataclass
class Document:
    page_content:str
    metadata:dict
    def model_copy(self,update):return replace(self,**update)

def doc(identifier):return Document(identifier,{'chunk_id':identifier,'doc_id':'report','page_index':0})

class HybridTests(unittest.TestCase):
    def test_rrf_rank_not_score_dedup_metadata_and_stable_ties(self):
        a,b,c=doc('a'),doc('b'),doc('c')
        a.metadata['dense_rank']=1
        other=doc('a');other.metadata['bm25_rank']=2
        result=reciprocal_rank_fusion([[a,b],[c,other]])
        self.assertEqual([d.metadata['chunk_id'] for d in result],['a','c','b'])
        self.assertAlmostEqual(result[0].metadata['rrf_score'],1/61+1/62)
        self.assertEqual(result[0].metadata['dense_rank'],1)
        self.assertEqual(result[0].metadata['bm25_rank'],2)
        duplicate=reciprocal_rank_fusion([[a,a]])
        self.assertAlmostEqual(duplicate[0].metadata['rrf_score'],1/61)
        self.assertEqual(reciprocal_rank_fusion([[],[]]),[])
        self.assertEqual(len(reciprocal_rank_fusion([[doc(str(i)) for i in range(60)]])),30)

    def test_custom_study_variants_merge_without_eight_variant_expansion(self):
        from financebench_rag.sharding import merge_shards
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paths=[]
            variants=['words500_corpus_bgeon_dense','words500_corpus_bgeon_hybrid']
            for i in range(2):
                path=root/str(i);paths.append(path)
                write_json(path/'manifest.json',{'settings':{'sizes':[500],'scopes':['corpus'],'rerank':[True],'variant_names':variants},
                    'shard':{'index':i,'count':2},'question_ids':[str(i)],'question_count':1})
                for variant in variants:
                    write_json(path/'rows'/variant/(str(i)+'.json'),{'variant':variant,'question_id':str(i),'status':'error'})
            m=merge_shards(paths,root/'merged')
            self.assertEqual(m['question_count'],2)
            self.assertEqual(len(list((root/'merged/rows').glob('*/*.json'))),4)

    def test_financial_tokenization(self):
        self.assertEqual(lexical_tokens('FY2023 EPS $1,234.50 AMCOR'),['fy2023','eps','1234.50','amcor'])

    def test_generation_failure_preserves_retrieval_and_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);v='words500_corpus_bgeon_hybrid'
            write_json(root/'manifest.json',{'question_count':2,'question_ids':['a','b'],'settings':{'variant_names':[v]}})
            write_json(root/'rows'/v/'a.json',{'question_id':'a','status':'error','retrieval':{'candidate_hit@30':1,'post_bge_hit@6':1}})
            s=report(root)['variants'][v]
            self.assertEqual(s['candidate_hit@30'],.5)
            self.assertEqual(s['errors'],1);self.assertEqual(s['missing'],1)
            self.assertIsNone(s['end_to_end_s/mean'])
            self.assertFalse(report(root)['attempts_complete'])
            write_json(root/'rows'/v/'b.json',{'question_id':'b','status':'error','retrieval':{'candidate_hit@30':0,'post_bge_hit@6':0}})
            finished=report(root)
            self.assertTrue(finished['attempts_complete'])
            self.assertFalse(finished['complete'])
            self.assertEqual(finished['variants'][v]['errors'],2)

    def test_real_bm25_when_dependency_available(self):
        try:from rank_bm25 import BM25Okapi
        except ImportError:self.skipTest('Install rank-bm25 for integration test')
        from financebench_rag.hybrid import BM25Search
        docs=[Document('AMCOR dividends cash',{'chunk_id':'a'}),Document('other content here',{'chunk_id':'b'}),Document('different material statement',{'chunk_id':'c'})]
        search=BM25Search(docs)
        self.assertEqual(search('amcor')[0].metadata['chunk_id'],'a')
        self.assertEqual(search('unfindableterm'),[])
