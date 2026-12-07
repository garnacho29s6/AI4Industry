"""One-time online downloads, then an offline index build. Never reads questions."""
import argparse,os
from pathlib import Path
from ai4industry.runtime import ROOT,config_at,model_specs,model_path,make_indexes,verify_kb,index_args,offline_env,write_json,read_json,environment_versions

def download(models,config):
    from huggingface_hub import snapshot_download,list_repo_files
    for name,(mid,rev) in model_specs(config).items():
        dest=models/name;dest.mkdir(parents=True,exist_ok=True)
        try:model_path(models,name,config);print('Already prepared:',name);continue
        except (ValueError,FileNotFoundError,KeyError):pass
        # Config/tokenizers for Qwen3.5 only, never load or download its weights.
        repo_files=list_repo_files(mid,revision=rev)
        top=[x for x in repo_files if '/' not in x]
        basic=[x for x in top if x.endswith(('.json','.txt','.model','.jinja','.tiktoken','.py','.md')) and not x.endswith('.safetensors.index.json') and not x.endswith('.bin.index.json')]
        weights=[x for x in top if x.endswith('.safetensors')]
        if name!='budget_tokenizer':
            if weights:basic+=weights+[x for x in top if x.endswith('.safetensors.index.json')]
            else:basic += [x for x in top if x.endswith('.bin') or x.endswith('.bin.index.json')]
            if not any(x.endswith(('.safetensors','.bin')) for x in basic):raise RuntimeError('No model weights at pinned revision: '+mid)
        snapshot_download(mid,revision=rev,local_dir=str(dest),allow_patterns=sorted(set(basic)))
        selected={x:(dest/x).stat().st_size for x in sorted(set(basic))}
        if not selected or 'config.json' not in selected:raise RuntimeError('Incomplete download: '+name)
        write_json(dest/'_preview_snapshot.json',{'model_id':mid,'revision':rev,'files':selected})
        print('Prepared:',name,flush=True)

def build(models,indexes,config,device):
    offline_env()
    environment_versions()
    from ai4industry.encoder import E5Encoder
    import torch,transformers
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu for index preparation only')
    verify_kb(ROOT/'knowledge_base');enc=E5Encoder(model_path(models,'encoder',config),device=device);idxs=make_indexes(ROOT/'knowledge_base')
    args=index_args(config,enc)
    marker=indexes/'build.json'
    try:old=read_json(marker)
    except (FileNotFoundError,ValueError):old={}
    reusable=old.get('implementation')=='e5-automodel-mean-pool-v1' and old.get('encoder_revision')==config['encoder_revision'] and old.get('device')==device and old.get('transformers')==transformers.__version__ and old.get('torch')==torch.__version__
    for name,idx in idxs.items():
        out=indexes/name
        try:
            if not reusable:raise ValueError('Missing or different build provenance')
            idx.load_dense(out,**args);print('Verified cached index:',name)
        except (FileNotFoundError,ValueError,KeyError):idx.build_dense(enc,out,batch_size=32,**args)
    write_json(indexes/'build.json',{'implementation':'e5-automodel-mean-pool-v1','encoder_id':config['encoder_id'],'encoder_revision':config['encoder_revision'],'device':device,'torch':torch.__version__,'transformers':transformers.__version__,'corpus':{k:v.sha256 for k,v in idxs.items()}})
    print('Indexes ready:',indexes)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--download',action='store_true');p.add_argument('--build-indexes',action='store_true');p.add_argument('--models-dir',type=Path,default=ROOT/'models');p.add_argument('--indexes-dir',type=Path,default=ROOT/'indexes');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args()
    if not (a.download or a.build_indexes):p.error('Choose --download and/or --build-indexes')
    config=config_at();models=a.models_dir.resolve();indexes=a.indexes_dir.resolve()
    if a.download:download(models,config)
    if a.build_indexes:build(models,indexes,config,a.device)
if __name__=='__main__':main()
