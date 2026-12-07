"""Check installed dependencies, CUDA and the multimodal processor import before downloading weights."""
import json,sys
from ai4industry.runtime import environment_versions,offline_env

def main():
    print(json.dumps(environment_versions(check=False),indent=2))
    environment_versions()
    offline_env()
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    import bitsandbytes
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; check GPU runtime and installed PyTorch')
    print('CUDA:',torch.version.cuda,'GPU:',torch.cuda.get_device_name(0),'VRAM GiB:',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
    print('Environment preflight OK. Real model loading and inference still required.')
if __name__=='__main__':main()
