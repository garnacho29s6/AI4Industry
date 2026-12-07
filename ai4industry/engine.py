"""Live retrieval + G4 generation. No benchmark IDs, rankings or gold used at runtime."""
from pathlib import Path
import time,re,threading
from .runtime import ROOT, offline_env, config_at,verify_kb,make_indexes,index_args,model_path,read_json,digest,environment_versions
from .retrieval import fuse,query_for
from .context import ContextBuilder
from .prompt import prompt_for
from .scoring import parse

class InvalidAnswer(RuntimeError):
    def __init__(self,result):
        self.result=result
        super().__init__('Model output failed the G4 answer parser; see raw output in diagnostics')

def validate_question(q):
    if not isinstance(q,dict):raise TypeError('Question must be a dictionary')
    allowed={'id','question','description','options','question_type'}
    if set(q)-allowed:raise ValueError('Unexpected fields; pass only inference fields, never gold/source metadata')
    if not isinstance(q.get('question'),str) or not q['question'].strip():raise ValueError('Missing question text')
    if q.get('question_type') not in {'single_choice','multi_answer','true_false'}:raise ValueError('Unsupported question_type')
    if q.get('description') is not None and not isinstance(q['description'],str):raise ValueError('description must be text or null')
    opts=q.get('options')
    if not isinstance(opts,dict) or len(opts)<2 or not all(isinstance(k,str) and re.fullmatch('[A-Z]',k) and isinstance(v,str) for k,v in opts.items()):raise ValueError('options must map uppercase letters to text')
    if q['question_type']=='true_false' and len(opts)!=2:raise ValueError('True/False requires two options')
    if 'id' in q and not isinstance(q['id'],str):raise ValueError('id must be a string')
    return {**q,'description':q.get('description')}

def canonical(parsed):
    if parsed is None:return None
    if type(parsed) is bool:return 'True' if parsed else 'False'
    if isinstance(parsed,list):return ','.join(parsed)
    return parsed

class AI4Industry:
    def __init__(self, root=ROOT, *, models_dir=None, indexes_dir=None, encoder_device=None):
        offline_env()
        self.environment=environment_versions()
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig,set_seed
        from .encoder import E5Encoder
        self.torch=torch;self.root=Path(root).resolve();self.kb=self.root/'knowledge_base';self.config=config_at(self.root)
        self.models_dir=Path(models_dir or self.root/'models').resolve();self.indexes_dir=Path(indexes_dir or self.root/'indexes').resolve()
        if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for the NF4 G4 baseline. Check nvidia-smi and torch.cuda.is_available().')
        self.gpu=torch.cuda.get_device_name(0);self._lock=threading.Lock()
        begin=time.perf_counter();self.kb_manifest=verify_kb(self.kb)
        self.indexes=make_indexes(self.kb)
        self.encoder=E5Encoder(model_path(self.models_dir,'encoder',self.config),device=encoder_device or self.config['encoder_device'])
        args=index_args(self.config,self.encoder)
        meta=read_json(self.indexes_dir/'build.json')
        if meta.get('implementation')!='e5-automodel-mean-pool-v1' or meta.get('encoder_revision')!=self.config['encoder_revision']:
            raise ValueError('Wrong embedding implementation/revision; use prepare.py --build-indexes')
        self.emb={k:idx.load_dense(self.indexes_dir/k,**args) for k,idx in self.indexes.items()}
        gpath=model_path(self.models_dir,'generator',self.config)
        self.processor=AutoProcessor.from_pretrained(str(gpath),local_files_only=True,trust_remote_code=False)
        # P4 counted max(Qwen3-VL tokenizer, Qwen3.5 tokenizer), so keep that rule without loading a second LLM.
        bp=AutoProcessor.from_pretrained(str(model_path(self.models_dir,'budget_tokenizer',self.config)),local_files_only=True,trust_remote_code=False)
        self.builder=ContextBuilder(self.kb,[self.processor.tokenizer,bp.tokenizer])
        del bp
        set_seed(42)
        qconf=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        self.model=AutoModelForImageTextToText.from_pretrained(str(gpath),local_files_only=True,trust_remote_code=False,dtype=torch.float16,device_map={'':0},quantization_config=qconf,attn_implementation='sdpa').eval()
        if not getattr(self.model,'is_loaded_in_4bit',False):raise RuntimeError('Unexpected non-NF4 load')
        # Explicit pad fallback; single input, no padded batch.
        tok=self.processor.tokenizer
        self.model.generation_config.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.cuda.synchronize();self.startup_seconds=time.perf_counter()-begin

    def retrieve(self,q):
        """One E5 query encode shared by D1 and D3, same RRF as P2/P3."""
        import numpy as np
        query=query_for(q);prefix='query: '
        n=len(self.encoder.tokenizer.encode(prefix+query,add_special_tokens=True,truncation=False))
        if n>512:raise ValueError('Query exceeds E5 limit; no silent truncation in preview')
        t=time.perf_counter();vec=self.encoder.encode([prefix+query],normalize_embeddings=True)[0];embed_seconds=time.perf_counter()-t
        rankings={};timing={'query_embedding_seconds':embed_seconds,'query_tokens':n}
        for name,index in self.indexes.items():
            t=time.perf_counter();a=index.bm25(query,40)
            scores=self.emb[name]@vec
            if not np.isfinite(scores).all():raise RuntimeError('Non-finite dense scores')
            b=[dict(index.rows[i],score=float(scores[i]),dense_query_tokens=n,dense_query_truncated=False) for i in np.argsort(-scores,kind='stable')[:40]]
            fused=fuse([a,b],weights=(.6,.4),constant=20,k=20,max_views_per_parent=1)
            rankings[name]=[r['id'] for r in fused];timing[name+'_search_seconds']=time.perf_counter()-t
        return rankings,timing

    def _model_inputs(self,q,evidence):
        from PIL import Image
        spec=evidence['image'];image=None;content=[];proc=self.processor
        if spec:
            path=self.kb/spec['path']
            if digest(path)!=spec['sha256']:raise ValueError('Image checksum mismatch')
            with Image.open(path) as im:image=im.convert('RGB')
            if image.size!=(spec['width'],spec['height']):raise ValueError('Image geometry mismatch')
            content.append({'type':'image','image':image})
        content.append({'type':'text','text':prompt_for(q,evidence['context'])})
        rendered=proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        if image is None:
            inputs=proc(text=[rendered],return_tensors='pt',add_special_tokens=False);actual=0
        else:
            inputs=proc(text=[rendered],images=[image],return_tensors='pt',add_special_tokens=False,do_resize=False)
            grid=inputs.get('image_grid_thw')
            if grid is None or len(grid)!=1:raise ValueError('Missing visual grid')
            t,h,w=map(int,grid[0].tolist());patch=int(proc.image_processor.patch_size);merge=int(proc.image_processor.merge_size);actual=t*h*w//(merge*merge)
            if t!=1 or (w*patch,h*patch)!=image.size or actual>512 or actual!=spec['estimated_visual_tokens']:raise ValueError('Unexpected processor geometry or token count')
        if 'attention_mask' not in inputs:raise ValueError('Processor did not supply attention_mask')
        torch=self.torch
        inputs={k:(v.to('cuda',dtype=torch.float16) if v.is_floating_point() else v.to('cuda')) if torch.is_tensor(v) else v for k,v in inputs.items()}
        if inputs['input_ids'].shape[0]!=1:raise ValueError('Batch size must be 1')
        return inputs,actual

    def predict_with_trace(self,question):
        q=validate_question(question)
        with self._lock:
            torch=self.torch;torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            rankings,timing=self.retrieve(q);torch.cuda.synchronize();retrieved=time.perf_counter()
            evidence=self.builder.build(rankings['text'],rankings['semantic']);assembled=time.perf_counter()
            inputs,visual=self._model_inputs(q,evidence);n=int(inputs['input_ids'].shape[-1]);torch.cuda.synchronize();prepared=time.perf_counter()
            with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=32,do_sample=False,use_cache=True)
            torch.cuda.synchronize();generated=time.perf_counter();tokens=out[0,n:]
            raw=self.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip();parsed=parse(raw,q);answer=canonical(parsed)
            end=time.perf_counter();num_out=int(tokens.numel())
            return {'id':q.get('id'),'answer':answer,'raw':raw,'valid':answer is not None,'gpu':self.gpu,'context_sha256':evidence['context_sha256'],'image_sha256':(evidence['image'] or {}).get('sha256'),'selected':evidence['selected'],'semantic':evidence['semantic'],'rankings':rankings,'input_tokens':n,'output_tokens':num_out,'visual_tokens':visual,'context_tokens':evidence['context_tokens_max'],'hit_max_new_tokens':num_out>=32,'retrieval_seconds':retrieved-start,'context_seconds':assembled-retrieved,'preprocess_seconds':prepared-assembled,'generation_seconds':generated-prepared,'postprocess_seconds':end-generated,'seconds':end-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,**timing}

    def predict(self,question):
        result=self.predict_with_trace(question)
        if not result['valid']:raise InvalidAnswer(result)
        return result['answer']
