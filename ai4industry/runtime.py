"""Shared runtime paths and integrity checks. No network clients are invoked here."""
from pathlib import Path
import hashlib,json,os
from .retrieval import ViewIndex

ROOT=Path(__file__).resolve().parent.parent

def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stable(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest_obj(obj):return hashlib.sha256(stable(obj).encode()).hexdigest()
def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def offline_env():
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['USE_TF']='0';os.environ['USE_TORCH']='1'

def config_at(root=ROOT):
    config=read_json(Path(root)/'config.json')
    # Fixed G4 protocol, not a generic tuning config.
    expected={'context_cap':1800,'semantic_cap':650,'vision_cap':512,'max_new_tokens':32,'retrieval_top_k':40,'fused_top_k':20,'rrf_weights':[.6,.4],'rrf_constant':20,'parent_cap':1,'quantization':'NF4-double-FP16','encoder_dtype':'float32','batch_size':1}
    for k,v in expected.items():
        if config.get(k)!=v:raise ValueError(f'Preview G4 protocol mismatch: {k}')
    return config

def verify_kb(root):
    root=Path(root);manifest=read_json(root/'manifest.json')
    for rel,h in manifest.items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or digest(p)!=h:raise ValueError(f'Knowledge base checksum mismatch: {rel}')
    return manifest

def make_indexes(kb):
    return {k:ViewIndex(Path(kb)/f,tokenizer_mode='technical') for k,f in {'text':'D1/search_views.jsonl','semantic':'D3/semantic_search_views.jsonl'}.items()}

def index_args(config,encoder):
    return dict(model_id=config['encoder_id'],model_revision=config['encoder_revision'],encoder_dtype=str(encoder.dtype),limit=512)

def model_specs(config):
    return {'generator':(config['model_id'],config['model_revision']), 'encoder':(config['encoder_id'],config['encoder_revision']), 'budget_tokenizer':(config['budget_tokenizer_id'],config['budget_tokenizer_revision'])}

def model_path(models_dir,name,config):
    path=Path(models_dir)/name
    marker=read_json(path/'_preview_snapshot.json')
    mid,rev=model_specs(config)[name]
    if marker.get('model_id')!=mid or marker.get('revision')!=rev:raise ValueError(f'Model revision mismatch: {name}')
    for rel,size in marker['files'].items():
        p=(path/rel).resolve()
        if not p.is_relative_to(path.resolve()) or not p.is_file() or p.stat().st_size!=size:raise ValueError(f'Model file missing/size mismatch: {name}/{rel}')
    return path

# Exact library pins from the P4 GPU run, plus P2 NumPy. CUDA torch is supplied by the target runtime.
PINNED={'transformers':'5.11.0','huggingface-hub':'1.33.0','tokenizers':'0.22.2','accelerate':'1.16.0','bitsandbytes':'0.50.2','pillow':'11.3.0','safetensors':'0.8.0','hf-xet':'1.8.0','numpy':'2.4.6'}
def environment_versions(check=True):
    import importlib.metadata as md
    import platform
    versions={}
    for p,v in PINNED.items():
        try:versions[p]=md.version(p)
        except md.PackageNotFoundError:versions[p]=None
    mismatch={p:{'expected':v,'actual':versions[p]} for p,v in PINNED.items() if versions[p]!=v}
    if check and mismatch:raise RuntimeError('Dependency versions differ from the Preview lock: '+json.dumps(mismatch)+'; install requirements.txt in a clean environment')
    for p in ['torch','torchvision','sentencepiece','einops']:
        try:versions[p]=md.version(p)
        except md.PackageNotFoundError:versions[p]=None
    return {'python':platform.python_version(),'packages':versions,'mismatch':mismatch}
