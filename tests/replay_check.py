"""Evaluator-only replay check against original P2/P3/P4 files. No cached rankings in production."""
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ai4industry.runtime import ROOT,config_at,model_path,offline_env,make_indexes,verify_kb
from ai4industry.retrieval import fuse,query_for
from ai4industry.context import ContextBuilder
from ai4industry.scoring import parse,is_correct
from ai4industry.prompt import prompt_for
from ai4industry.engine import validate_question

def read(z,name):return json.loads(z.read(name))
def jsonl(z,name):return {r['id']:r for r in map(json.loads,z.read(name).splitlines())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['dev','p2','p3','p4']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--models-dir',type=Path,help='Optional: real-tokenizer replay check, using prepared local models');p.add_argument('--original-notebook',type=Path,help='Optional: compare against original trusted P4 source with a mock tokenizer');p.add_argument('--out',type=Path);a=p.parse_args()
    with zipfile.ZipFile(a.dev) as dev,zipfile.ZipFile(a.p2) as p2,zipfile.ZipFile(a.p3) as p3,zipfile.ZipFile(a.p4) as p4:
        qs=read(dev,'inference_input.json');gold={q['id']:q for q in read(dev,'questions.json')};t=jsonl(p3,'K0_baseline.jsonl');s=jsonl(p2,'small_retrieval.jsonl');old=read(p4,'normal_contexts.json');pred=jsonl(p4,'qwen3vl_G4.jsonl');protocol=read(p4,'protocol.json')
    assert len(qs)==252 and len({q['id'] for q in qs})==252 and {q['id'] for q in qs}==set(gold)==set(t)==set(s)==set(old)==set(pred)
    idxs=make_indexes(ROOT/'knowledge_base');verify_kb(ROOT/'knowledge_base')
    class MockTokenizer:
        def encode(self,text,**kwargs):return text.split()
    if a.models_dir:
        offline_env();from transformers import AutoProcessor
        cfg=config_at();processors=[AutoProcessor.from_pretrained(str(model_path(a.models_dir,k,cfg)),local_files_only=True,trust_remote_code=False) for k in ['generator','budget_tokenizer']];tokenizers=[x.tokenizer for x in processors]
    else:tokenizers=[MockTokenizer()]
    b=ContextBuilder(ROOT/'knowledge_base',tokenizers);counts={k:0 for k in ['text_bm25_exact','semantic_bm25_exact','text_rrf_exact','semantic_rrf_exact','mock_context_valid','real_context_exact','original_refactor_context_exact','historical_correct','historical_invalid']}
    ref=None
    if a.original_notebook:
        assert not a.models_dir,'Use original source comparison as separate mock run'
        nb=json.loads(a.original_notebook.read_text());code=''.join(nb['cells'][8]['source']);code=code[code.index('def join'):code.index('def build_normal')]
        # Execute only known original context function definitions, not notebook setup/inference.
        import ast
        tree=ast.parse(code);assert all(isinstance(n,ast.FunctionDef) for n in tree.body)
        ref={k:getattr(b,k) for k in ['PARENTS','BLOCKS','VIEWS','SEM','CAT','KB','TOP_K','SEM_CAP','VISION_CAP','CONTEXT_CAP','count','sha']};ref['hash_text']=lambda x:hashlib.sha256(x.encode()).hexdigest();exec(compile(tree,'original P4 context functions','exec'),ref)
    mismatches=[]
    for q in qs:
        q=validate_question(q);i=q['id'];query=query_for(q);rankings={}
        for name,st,fkey in [('text',t[i]['stages'],'rrf'),('semantic',s[i]['indexes']['semantic']['stages'],'rrf20_cap1')]:
            bm=idxs[name].bm25(query,40);bmok=[r['id'] for r in bm]==[r['id'] for r in st['bm25']] and all(abs(r['score']-v['score'])<1e-9 for r,v in zip(bm,st['bm25']));counts[name+'_bm25_exact']+=bmok
            ranks=fuse([bm,st['dense']],weights=(.6,.4),constant=20,k=20,max_views_per_parent=1);rids=[r['id'] for r in ranks];rrfok=rids==[r['id'] for r in st[fkey]];counts[name+'_rrf_exact']+=rrfok;rankings[name]=rids
            if not bmok or not rrfok:mismatches.append({'id':i,'branch':name,'bm25_exact':bmok,'rrf_exact':rrfok})
        r=b.build(rankings['text'],rankings['semantic']);assert r['context_tokens_max']<=1800 and len(r['selected'])<=4
        assert r['context_sha256']==hashlib.sha256(r['context'].encode()).hexdigest();assert q['question'] in prompt_for(q,r['context'])
        counts['mock_context_valid']+=not bool(a.models_dir)
        if a.models_dir:
            match=r==old[i]['G4'];counts['real_context_exact']+=match
            if not match:mismatches.append({'id':i,'real_context_exact':False})
        if ref:
            ref['REPLAY']={'rankings':{'K0_baseline':{i:rankings['text']},'D3':{i:rankings['semantic']}}};sem,sm=ref['make_sem'](i);budget=1800-ref['count'](sem)-16 if sem else 1800;text,selected=ref['make_text'](i,'K0_baseline',budget,sm['exclude'] if sm else []);combo=ref['join']([text,sem]);original=ref['record'](combo,selected,sm,ref['image_spec'](sm['asset_id']) if sm else None);match=r==original;counts['original_refactor_context_exact']+=match
            if not match:mismatches.append({'id':i,'refactor_exact':False})
        parsed=parse(pred[i]['raw'],gold[i]);counts['historical_correct']+=is_correct(parsed,gold[i]);counts['historical_invalid']+=parsed is None
        assert pred[i]['context_sha256']==old[i]['G4']['context_sha256'] and pred[i]['image_sha256']==(old[i]['G4']['image'] or {}).get('sha256')
    report={'n':len(qs),'counts':counts,'real_tokenizer_tested':bool(a.models_dir),'original_context_source_tested':bool(ref),'dense_rankings':'historical replay only','gpu_inference_tested':False,'historical_accuracy':counts['historical_correct']/len(qs),'mismatches':mismatches}
    if a.out:a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2));assert not mismatches
if __name__=='__main__':main()
