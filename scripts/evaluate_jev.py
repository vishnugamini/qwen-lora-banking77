"""Evaluate out-of-the-box Jev with the published names-only Choice prompt."""
import argparse
import asyncio
import getpass
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
import httpx2
from common import ROOT,read_jsonl,write_json

async def evaluate(args):
    key=os.environ.pop('JEV_API_KEY',None) or getpass.getpass('Jev API key: ')
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'results/jev_out_of_box/config.json').read_text())
    config.update(concurrency=args.concurrency,model=args.model)
    assert all(value is None for value in config['criteria'].values())
    write_json(out/'config.json',config)
    dataset=read_jsonl(ROOT/'data/splits/test.jsonl')
    if args.limit is not None:dataset=dataset[:args.limit]
    semaphore=asyncio.Semaphore(args.concurrency)
    errors=Counter();records=[];latencies=[]
    limits=httpx2.Limits(max_connections=args.concurrency,max_keepalive_connections=args.concurrency,keepalive_expiry=30)
    started=time.perf_counter()
    async with httpx2.AsyncClient(limits=limits,timeout=60) as client:
        async def call(row):
            async with semaphore:
                payload={'model':args.model,'state':row['text'],'questions':{'intent':{
                    'type':'choice','instructions':config['instructions'],'criteria':config['criteria']}}}
                for attempt in range(5):
                    tic=time.perf_counter()
                    response=await client.post(config['endpoint'],headers={'Authorization':'Bearer '+key},json=payload)
                    latency=time.perf_counter()-tic
                    if response.status_code!=200:
                        code=response.status_code;errors[str(code)]+=1
                        if code not in [408,429,500,502,503,504,529] or attempt==4:
                            raise RuntimeError(f'Jev returned HTTP {code}')
                        delay=min(2**attempt,30)
                        after=response.headers.get('Retry-After','')
                        if after.isdigit():delay=max(delay,min(int(after),60))
                        await asyncio.sleep(delay);continue
                    result=response.json();answer=result['answers']['intent'];prediction=answer['choice']
                    assert prediction in config['criteria']
                    assert set(answer['probabilities'])==set(config['criteria'])
                    assert answer['probabilities'][prediction]>=max(answer['probabilities'].values())-.001
                    records.append(dict(row,prediction=prediction,correct=prediction==row['label'],
                        model=result['model'],confidence=answer.get('confidence'),probabilities=answer['probabilities'],
                        latency_seconds=latency,usage=result.get('usage',{}),attempts=attempt+1))
                    latencies.append(latency)
                    if len(records)%100==0 or len(records)==len(dataset):
                        print(len(records),len(dataset),flush=True)
                    return
        await asyncio.gather(*(call(row) for row in dataset))
        api_seconds=time.perf_counter()-started
    records.sort(key=lambda r:r['source_index'])
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    total_seconds=time.perf_counter()-started
    correct=sum(r['correct'] for r in records)
    write_json(out/'metrics.json',{'model':args.model,'concurrency':args.concurrency,'n':len(records),
        'correct':correct,'accuracy':correct/len(records),'invalid_label_count':0,
        'api_batch_seconds':api_seconds,'total_inference_seconds':total_seconds,
        'mean_request_seconds':statistics.mean(latencies),'error_events':dict(errors),
        'timing_method':'Total includes client construction, connections, responses, validation, and writing predictions.'})
    print(f'{correct}/{len(records)} correct; {100*correct/len(records):.2f}%; {total_seconds:.2f} seconds',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--concurrency',type=int,default=64)
    parser.add_argument('--model',default='jev-1.14.0')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.concurrency<1 or (args.limit is not None and args.limit<1):parser.error('Concurrency and limit must be positive.')
    asyncio.run(evaluate(args))
