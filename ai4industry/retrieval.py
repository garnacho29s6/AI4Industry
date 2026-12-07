from pathlib import Path
from collections import Counter
from statistics import mean
import hashlib, math, json,re,unicodedata
def tokenize(text):
    return re.findall(r'[^\W_]+(?:[-./][^\W_]+)*', unicodedata.normalize('NFC', text).casefold(), flags=re.UNICODE)
def load_rows(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]

class ViewIndex:
    def __init__(self, path, *, tokenizer_mode="legacy", k1=1.5, b=0.75):
        from .technical_tokenizer import tokenize_v2
        if tokenizer_mode not in ("legacy","technical"):raise ValueError("unknown tokenizer")
        self.tokenize=tokenize_v2 if tokenizer_mode=="technical" else tokenize
        self.k1,self.b=k1,b
        self.path=Path(path);self.rows=load_rows(path)
        self.ids=[r['id'] for r in self.rows];self.texts=[r['text'] for r in self.rows]
        if len(set(self.ids))!=len(self.ids):raise ValueError('duplicate view ID')
        self.by_id=dict(zip(self.ids,self.rows));self.counts=[Counter(self.tokenize(t)) for t in self.texts]
        self.lengths=[sum(c.values()) for c in self.counts];self.avgdl=mean(self.lengths) or 1
        df=Counter(t for c in self.counts for t in c);n=len(self.rows)
        self.idf={t:math.log(1+(n-d+.5)/(d+.5)) for t,d in df.items()}
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def bm25(self, query, k=40):
        terms=sorted(set(self.tokenize(query)));scores=[]
        for i,c in enumerate(self.counts):
            norm=self.k1*(1-self.b+self.b*self.lengths[i]/self.avgdl)
            score=sum(self.idf.get(t,0)*c[t]*(self.k1+1)/(c[t]+norm) for t in terms if c[t])
            if score>0:scores.append((i,score))
        return [dict(self.rows[i],score=s) for i,s in sorted(scores,key=lambda x:(-x[1],x[0]))[:k]]
    def token_audit(self,tokenizer,limit=512,prefix='passage: '):
        lens=[len(tokenizer.encode(prefix+t,add_special_tokens=True,truncation=False)) for t in self.texts]
        return {'count':len(lens),'limit':limit,'max_tokens':max(lens,default=0),'over_limit':[{'id':i,'tokens':n} for i,n in zip(self.ids,lens) if n>limit]}
    def build_dense(self, encoder, output_dir, *, model_id, batch_size=32, prefix='passage: ',limit=512,allow_truncation=False,model_revision=None,encoder_dtype=None):
        import numpy as np
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
        if not isinstance(model_id,str) or not model_id:raise ValueError('model_id required')
        limit=min(limit,int(encoder.max_seq_length))
        audit=self.token_audit(encoder.tokenizer,limit,prefix)
        (out/'token_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        if audit['over_limit'] and not allow_truncation:raise ValueError(f"{len(audit['over_limit'])} views exceed token limit; inspect {out/'token_audit.json'}")
        # Enforce the audited limit rather than relying on encoder's implicit truncation.
        old=encoder.max_seq_length
        try:
            encoder.max_seq_length=limit
            emb=np.asarray(encoder.encode([prefix+t for t in self.texts],batch_size=batch_size,normalize_embeddings=True,show_progress_bar=True),dtype=np.float32)
        finally:encoder.max_seq_length=old
        if emb.ndim!=2 or len(emb)!=len(self.ids) or not np.isfinite(emb).all():raise ValueError('invalid embedding matrix')
        np.save(out/'embeddings.npy',emb)
        info={'corpus_sha256':self.sha256,'model_id':model_id,'model_revision':model_revision,'encoder_dtype':encoder_dtype,'prefix':prefix,'ids':self.ids,'shape':list(emb.shape),'limit':limit,'allow_truncation':allow_truncation,'embeddings_sha256':hashlib.sha256((out/'embeddings.npy').read_bytes()).hexdigest()}
        (out/'index.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
        return emb
    def load_dense(self, output_dir, *, model_id, prefix='passage: ',model_revision=None,encoder_dtype=None,limit=512,allow_truncation=False):
        import numpy as np
        out=Path(output_dir);info=json.loads((out/'index.json').read_text());matrix=out/'embeddings.npy'
        if any(info.get(k)!=v for k,v in dict(model_revision=model_revision,encoder_dtype=encoder_dtype,limit=limit,allow_truncation=allow_truncation).items()):raise ValueError('index configuration mismatch; rebuild')
        if info['corpus_sha256']!=self.sha256 or info['ids']!=self.ids or info['model_id']!=model_id or info['prefix']!=prefix or info['embeddings_sha256']!=hashlib.sha256(matrix.read_bytes()).hexdigest():raise ValueError('index provenance mismatch; rebuild')
        emb=np.load(matrix,allow_pickle=False)
        if list(emb.shape)!=info['shape'] or len(emb)!=len(self.ids) or not np.isfinite(emb).all():raise ValueError('invalid saved index')
        return emb
    def dense(self,query,encoder,embeddings,k=40,prefix='query: ',allow_truncation=False):
        import numpy as np
        if len(embeddings)!=len(self.ids):raise ValueError('matrix length mismatch')
        n=len(encoder.tokenizer.encode(prefix+query,add_special_tokens=True,truncation=False))
        if n>encoder.max_seq_length and not allow_truncation:raise ValueError('query exceeds encoder limit')
        vec=np.asarray(encoder.encode([prefix+query],normalize_embeddings=True,show_progress_bar=False)[0],dtype=np.float32)
        scores=embeddings@vec
        if not np.isfinite(scores).all():raise ValueError('invalid dense scores')
        inds=np.argsort(-scores,kind='stable')[:k]
        return [dict(self.rows[i],score=float(scores[i]),dense_query_tokens=n,dense_query_truncated=n>encoder.max_seq_length) for i in inds]

def fuse(rankings,weights=(.6,.4),constant=20,k=20,max_views_per_parent=None):
    if len(rankings)!=len(weights) or constant<0 or any(w<0 for w in weights):raise ValueError('invalid RRF parameters')
    scores={};rows={}; traces={}
    for source,(ranking,w) in enumerate(zip(rankings,weights)):
        if not w:continue
        seen=set()
        for rank,row in enumerate(ranking,1):
            i=row['id']
            if i in seen:continue
            seen.add(i);rows[i]=row;scores[i]=scores.get(i,0)+w/(constant+rank)
            name=("bm25","dense")[source] if source<2 else str(source)
            traces.setdefault(i,{}).update({name+"_rank":rank,name+"_score":row["score"],**{k:v for k,v in row.items() if k.startswith("dense_query_")}})
    out=[];counts=Counter()
    for i in sorted(scores,key=lambda i:(-scores[i],i)):
        r=rows[i];pid=r.get("parent_id",r.get("asset_id",i))
        if max_views_per_parent is not None and counts[pid]>=max_views_per_parent:continue
        out.append(dict(r,rrf_score=scores[i],**traces[i]));counts[pid]+=1
        if len(out)>=k:break
    return out


def query_for(q):
    return "\n".join([q.get("description") or "",q["question"],*q["options"].values()]).strip()
