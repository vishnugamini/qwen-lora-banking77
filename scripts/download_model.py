"""Download the pinned, unquantized Qwen checkpoint."""
from huggingface_hub import snapshot_download
from common import MODEL, REVISION

if __name__=='__main__':
    snapshot_download('Qwen/Qwen3-0.6B',revision=REVISION,local_dir=str(MODEL),
        allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
