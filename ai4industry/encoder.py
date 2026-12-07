"""E5 in the same Transformers environment as the generator.
Mean pooling and L2 normalization follow the upstream E5 model card.
"""
from pathlib import Path

class E5Encoder:
    max_seq_length = 512
    def __init__(self, model_path, device='cuda'):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch=torch
        self.device=torch.device(device)
        self.dtype=torch.float32
        self.tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False,dtype=torch.float32).to(self.device).eval()

    def encode(self, texts, *, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        import numpy as np
        torch=self.torch
        if isinstance(texts,str):raise TypeError('Pass a list of strings')
        if not texts:raise ValueError('Empty embedding batch')
        result=[]
        with torch.inference_mode():
            for i in range(0,len(texts),batch_size):
                batch=texts[i:i+batch_size]
                inp=self.tokenizer(batch,padding=True,truncation=False,return_tensors='pt')
                if inp['input_ids'].shape[1]>self.max_seq_length:
                    raise ValueError('E5 input exceeds 512 tokens; no silent truncation')
                inp={k:v.to(self.device) for k,v in inp.items()}
                h=self.model(**inp).last_hidden_state
                mask=inp['attention_mask'].unsqueeze(-1).bool()
                pooled=h.masked_fill(~mask,0.0).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
                if normalize_embeddings:pooled=torch.nn.functional.normalize(pooled,p=2,dim=1)
                result.append(pooled.float().cpu().numpy())
                if show_progress_bar and (i//batch_size)%10==0:print(f'Encoded {min(i+batch_size,len(texts))}/{len(texts)}',flush=True)
        return np.concatenate(result,axis=0).astype(np.float32,copy=False)
