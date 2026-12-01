"""Evaluate the base model or an adapter, without changing weights."""
import argparse,json
from pathlib import Path
from collections import Counter
from common import ROOT,MODEL,prompt_for,read_jsonl,write_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--adapter',type=Path)
    p.add_argument('--labels',action='store_true')
    p.add_argument('--limit',type=int,help='Evaluate the first N messages for a quick check.')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    model,tok=load(str(MODEL),adapter_path=str(args.adapter) if args.adapter else None)
    model.eval()
    rows=read_jsonl(ROOT/'data/splits/test.jsonl')
    if args.limit is not None:
        if args.limit<1:p.error('--limit must be positive')
        rows=rows[:args.limit]
    labels=json.loads((ROOT/'data/manifest.json').read_text())['labels']
    records=[]
    with (args.output/'predictions.jsonl').open('w') as f:
        for i in range(0,len(rows),32):
            part=rows[i:i+32]
            prompts=[tok.apply_chat_template([{'role':'user','content':prompt_for(r['text'],args.labels)}],
                tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False) for r in part]
            result=batch_generate(model,tok,prompts,max_tokens=24,completion_batch_size=4,prefill_batch_size=2)
            for r,pred in zip(part,result.texts):
                pred=pred.strip()
                record=dict(r,prediction=pred,correct=pred==r['label'])
                records.append(record);f.write(json.dumps(record)+'\n')
            f.flush()
            print(len(records),len(rows),sum(r['correct'] for r in records)/len(records),flush=True)
            mx.clear_cache()
    write_json(args.output/'metrics.json',{'n':len(records),'correct':sum(r['correct'] for r in records),
        'accuracy':sum(r['correct'] for r in records)/len(records),
        'invalid_label_count':sum(r['prediction'] not in labels for r in records),
        'labels_in_prompt':args.labels,'adapter':str(args.adapter) if args.adapter else None})

if __name__=='__main__':main()
