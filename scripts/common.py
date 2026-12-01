"""Shared paths and the exact prompts used in the experiments."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL=Path(os.environ.get('QWEN_MODEL',ROOT/'models'/'qwen3-0.6b'))
SEED=42
PROMPT=('Classify the banking customer message into its BANKING77 intent. '
        'Return only the exact intent label, with no explanation.\nMessage: ')
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]

def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n')

def prompt_for(text,labels=False):
    inventory=json.loads((ROOT/'data'/'manifest.json').read_text())['labels']
    prefix='Allowed intent labels:\n'+'\n'.join(inventory)+'\n\n' if labels else ''
    return prefix+PROMPT+text
