"""Offline structural tests; no real tokenizer, embedding model or GPU required."""
import unittest,tempfile,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ai4industry.runtime import ROOT,verify_kb,make_indexes,config_at
from ai4industry.engine import validate_question,canonical
from ai4industry.context import ContextBuilder
from ai4industry.retrieval import fuse,query_for,ViewIndex
from ai4industry.scoring import parse,is_correct
from ai4industry.prompt import prompt_for

class MockTokenizer:
    def encode(self,text,**kwargs):return text.split()

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb=ROOT/'knowledge_base';cls.index=make_indexes(cls.kb);cls.builder=ContextBuilder(cls.kb,[MockTokenizer(),MockTokenizer()]);cls.q=json.loads((ROOT/'example_question.json').read_text())
    def test_release_config(self):
        self.assertEqual(config_at()['batch_size'],1)
    def test_kb_integrity(self):
        self.assertEqual(len(verify_kb(self.kb)),193)
        self.assertEqual(len(self.index['text'].rows),1287)
        self.assertEqual(len(self.index['semantic'].rows),456)
        self.assertEqual(len(self.builder.PARENTS),836)
        self.assertEqual(len({r["parent_id"] for r in self.index["text"].rows}),824)
        self.assertEqual(len(self.builder.SEM),187)
        self.assertEqual(len(self.builder.CAT),187)
    def test_image_geometry(self):
        from PIL import Image
        for aid in self.builder.CAT:
            spec=self.builder.image_spec(aid)
            with Image.open(self.kb/spec['path']) as im:
                self.assertEqual(im.size,(spec['width'],spec['height']))
            w,h=spec['width'],spec['height'];self.assertEqual(w%32,0);self.assertEqual(h%32,0);self.assertEqual(w*h//1024,spec['estimated_visual_tokens']);self.assertLessEqual(spec['estimated_visual_tokens'],512)
    def test_no_gold(self):
        with self.assertRaises(ValueError):validate_question(dict(self.q,answer='A'))
        with self.assertRaises(ValueError):validate_question(dict(self.q,source_page=1))
        self.assertEqual(validate_question(self.q),self.q)
    def test_context(self):
        ranking={k:[x['id'] for x in fuse([idx.bm25(query_for(self.q),40),idx.bm25(query_for(self.q),40)],k=20,max_views_per_parent=1)] for k,idx in self.index.items()}
        r=self.builder.build(ranking['text'],ranking['semantic']);self.assertLessEqual(r['context_tokens_max'],1800);self.assertLessEqual(len(r['selected']),4)
        self.assertEqual(len({p['parent_id'] for p in r['selected']}),len(r['selected']))
        self.assertEqual(r['context_sha256'],hashlib.sha256(r['context'].encode()).hexdigest())
        self.assertNotIn('answer',validate_question(self.q))
        prompt=prompt_for(self.q,r['context']);self.assertIn('Đáp án:',prompt);self.assertIn(self.q['question'],prompt)
    def test_fuse(self):
        a=[{'id':'a','parent_id':'p','score':2},{'id':'b','parent_id':'p','score':1}];b=[{'id':'c','parent_id':'q','score':2},{'id':'a','parent_id':'p','score':1}]
        r=fuse([a,b],k=20,max_views_per_parent=1);self.assertEqual([x['id'] for x in r],['a','c'])
    def test_parser(self):
        self.assertEqual(canonical(parse('A',self.q)),'A');self.assertIsNone(parse('A vì nó đúng',self.q))
        m=dict(self.q,question_type='multi_answer');self.assertEqual(canonical(parse('C,A',m)),'A,C');self.assertIsNone(parse('A,A',m))
        tf=dict(self.q,question_type='true_false',options={'A':'Đúng','B':'Sai'});self.assertEqual(canonical(parse('False',tf)),'False');self.assertEqual(canonical(parse('A',tf)),'True')
    def test_index_cache_provenance(self):
        import numpy as np
        class FakeEncoder:
            max_seq_length=512;tokenizer=MockTokenizer();dtype='float32'
            def encode(self,texts,**kw):return np.array([[1.,0.] if 'RS' in t else [0.,1.] for t in texts],dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);f=d/'views.jsonl';f.write_text('\n'.join(json.dumps(r) for r in [{'id':'a','text':'RS-232','parent_id':'pa'},{'id':'b','text':'Modbus','parent_id':'pb'}]));idx=ViewIndex(f,tokenizer_mode='technical');args=dict(model_id='test',model_revision='rev',encoder_dtype='float32',limit=512)
            m=idx.build_dense(FakeEncoder(),d/'index',**args);self.assertEqual(m.shape,(2,2));self.assertTrue(np.array_equal(m,idx.load_dense(d/'index',**args)))
            with self.assertRaises(ValueError):idx.load_dense(d/'index',**dict(args,model_revision='wrong'))
    def test_empty_rankings(self):
        r=self.builder.build([],[]);self.assertEqual(r['context'],'');self.assertIsNone(r['image'])

if __name__=='__main__':unittest.main(verbosity=2)
