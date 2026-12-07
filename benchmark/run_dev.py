"""Live end-to-end development evaluation. External gold read AFTER inference."""
import argparse,json,sys,time,os,zipfile,statistics,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ai4industry import AI4Industry
from ai4industry.runtime import ROOT,digest_obj,digest,write_json,read_json
from ai4industry.scoring import parse,is_correct

def percentile(xs,p):
    xs=sorted(xs);pos=(len(xs)-1)*p;lo=int(pos);hi=min(lo+1,len(xs)-1);return xs[lo]+(xs[hi]-xs[lo])*(pos-lo)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dev-zip',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--models-dir',type=Path);p.add_argument('--indexes-dir',type=Path);p.add_argument('--encoder-device',choices=['cpu','cuda']);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.dev_zip) as z:qs=json.loads(z.read('inference_input.json'))
    if len(qs)!=252 or len({q['id'] for q in qs})!=252:raise ValueError('Expected full 252-question development release')
    if any(set(q)!={'id','question','description','options','question_type'} for q in qs):raise ValueError('Unexpected input fields')
    ai=AI4Industry(models_dir=a.models_dir,indexes_dir=a.indexes_dir,encoder_device=a.encoder_device)
    # Independent example warmup; exclude model load and warmup from per-request latency.
    warmup=ai.predict_with_trace(read_json(ROOT/'example_question.json'))
    print('Warmup seconds:',warmup['seconds'],flush=True)
    import torch,transformers
    protocol={'config':ai.config,'input_hash':digest_obj(qs),'kb':ai.kb_manifest,'index_hashes':{k:digest(ai.indexes_dir/k/'index.json') for k in ai.indexes},'code_hashes':{p.name:digest(p) for p in sorted((ROOT/'ai4industry').glob('*.py'))},'encoder_device':str(ai.encoder.device),'environment':ai.environment,'torch':torch.__version__,'transformers':transformers.__version__,'gpu':ai.gpu,'warmup':'example_question.json'}
    key=digest_obj(protocol);pf=a.out/'protocol.json'
    if pf.exists() and read_json(pf)!=protocol:raise ValueError('Resume protocol changed; choose a new --out directory')
    write_json(pf,protocol);path=a.out/'predictions.jsonl';old={}
    if path.exists():
        raw=path.read_bytes();good=[];lines=raw.splitlines(keepends=True)
        for i,line in enumerate(lines):
            try:r=json.loads(line)
            except (ValueError,UnicodeDecodeError):
                if i!=len(lines)-1:raise
                break
            if r['id'] in old or r['protocol_hash']!=key:raise ValueError('Checkpoint mismatch')
            old[r['id']]=r;good.append(line if line.endswith(b'\n') else line+b'\n')
        if b''.join(good)!=raw:path.write_bytes(b''.join(good))
    if set(old)-{q['id'] for q in qs}:raise ValueError('Unexpected checkpoint ID')
    for q in qs:
        if q['id'] in old:continue
        r=ai.predict_with_trace(q);r['protocol_hash']=key
        with path.open('a',encoding='utf8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        old[q['id']]=r
        if len(old)%10==0 or len(old)==252:print(f'{len(old)}/252',flush=True)
    # Scoring is isolated from retrieval, prompts and generation.
    with zipfile.ZipFile(a.dev_zip) as z:gold={q['id']:q for q in json.loads(z.read('questions.json'))}
    if set(gold)!=set(old):raise ValueError('Gold mismatch')
    groups={'overall':list(gold),'text':[i for i in gold if i.startswith('dev-')],'multimodal':[i for i in gold if i.startswith('mm-')],'multi_answer':[i for i,q in gold.items() if q['question_type']=='multi_answer'],'true_false':[i for i,q in gold.items() if q['question_type']=='true_false']}
    report={}
    for name,ids in groups.items():
        if not ids:continue
        rows=[old[i] for i in ids];parsed=[parse(r['raw'],gold[i]) for r,i in zip(rows,ids)];correct=sum(is_correct(x,gold[i]) for x,i in zip(parsed,ids));r={'n':len(ids),'correct':correct,'accuracy':correct/len(ids),'invalid_rate':sum(x is None for x in parsed)/len(ids),'mean_input_tokens':statistics.mean(x['input_tokens'] for x in rows),'mean_output_tokens':statistics.mean(x['output_tokens'] for x in rows),'peak_allocated_gib':max(x['peak_allocated_gib'] for x in rows),'peak_reserved_gib':max(x['peak_reserved_gib'] for x in rows)}
        if name=='multi_answer':
            f1=[]
            for x,i in zip(parsed,ids):
                target=set(gold[i]['answer']);actual=set(x) if isinstance(x,list) else set();den=len(target)+len(actual);f1.append(2*len(target&actual)/den if den else 1.0)
            r['multi_f1']=statistics.mean(f1)
        for field in ['seconds','retrieval_seconds','context_seconds','preprocess_seconds','generation_seconds']:
            r[field]={f'p{int(p*100)}':percentile([x[field] for x in rows],p) for p in [.5,.95,.99]}
        report[name]=r
    write_json(a.out/'report.json',{'protocol_hash':key,'startup_seconds':ai.startup_seconds,'warmup_seconds':warmup['seconds'],'results':report});print(json.dumps(report['overall'],indent=2));
    with zipfile.ZipFile(a.out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['protocol.json','predictions.jsonl','report.json']:z.write(a.out/f,f)
if __name__=='__main__':main()
