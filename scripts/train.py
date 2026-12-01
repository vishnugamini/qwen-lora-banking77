"""Train and evaluate Qwen3-0.6B LoRA adapters on BANKING77.

Run with python scripts/train.py --name RUN --rank 8 [--labels].
"""
import gc
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.tuner.trainer import train, evaluate, TrainingArgs, default_loss
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.utils import linear_to_lora_layers
from common import ROOT as ORIGINAL, MODEL, PROMPT, SEED, read_jsonl, write_json

DEST = ORIGINAL / 'runs'


def run_variant(name, rank, include_labels, *, epochs=2, first_epoch=1,
                resume_adapter=None, optimizer=None, output_root=None):
    started=time.time()
    out=(Path(output_root) if output_root is not None else DEST)/name
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'training_metrics.jsonl').exists(), 'Use a fresh directory for a new training run.'
    mx.random.seed(SEED)
    np.random.seed(SEED)
    mx.reset_peak_memory()
    rows={s:read_jsonl(ORIGINAL/'data'/'splits'/f'{s}.jsonl') for s in ['train','valid','test']}
    labels=json.loads((ORIGINAL/'data'/'manifest.json').read_text())['labels']
    prefix=('Allowed intent labels:\n'+'\n'.join(labels)+'\n\n') if include_labels else ''
    prompt=prefix+PROMPT
    (out/'prompt.txt').write_text(prompt+'{customer_message}\n')
    model,tok=load(str(MODEL))
    model.eval()

    def prompt_ids(row):
        return tok.apply_chat_template([{'role':'user','content':prompt+row['text']}],
            tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)

    def encode(row):
        p=prompt_ids(row)
        answer=tok.encode(row['label']+'<|im_end|>',add_special_tokens=False)
        return p+answer,len(p)

    encoded={s:[encode(r) for r in rs] for s,rs in rows.items()}
    answer_width=max(len(ids)-offset for es in encoded.values() for ids,offset in es)
    max_sequence=max(len(ids) for es in encoded.values() for ids,_ in es)
    assert max_sequence<=640

    def batches(dataset,batch_size,max_seq_length,loop=False,**kwargs):
        rng=np.random.default_rng(SEED)
        if loop:
            for _ in range(first_epoch-1):rng.permutation(len(dataset))
        while True:
            indices=rng.permutation(len(dataset)) if loop else np.arange(len(dataset))
            for start in range(0,len(indices),batch_size):
                items=[dataset[int(i)] for i in indices[start:start+batch_size]]
                width=max(len(x[0]) for x in items)
                assert width<=max_seq_length
                padded=np.zeros((len(items),width),dtype=np.int32)
                lengths=[]
                for j,(ids,offset) in enumerate(items):
                    padded[j,:len(ids)]=ids
                    lengths.append((offset,len(ids)-1))
                yield mx.array(padded),mx.array(lengths)
            if not loop:break

    def answer_loss(model,batch,lengths):
        # Same teacher-forced answer-token CE as default_loss. Run the full
        # transformer on the full prompt, but project to the large vocabulary
        # only at supervised answer positions. No prompt tokens are truncated.
        hidden=model.model(batch[:,:-1])
        target_pos=lengths[:,0:1]+mx.arange(answer_width)[None,:]
        mask=target_pos<=lengths[:,1:2]
        hidden_pos=mx.minimum(target_pos-1,hidden.shape[1]-1)
        h=mx.take_along_axis(hidden,hidden_pos[:,:,None],axis=1)
        logits=model.model.embed_tokens.as_linear(h)
        target_pos=mx.minimum(target_pos,batch.shape[1]-1)
        targets=mx.take_along_axis(batch,target_pos,axis=1)
        ce=nn.losses.cross_entropy(logits,targets)*mask
        return ce.astype(mx.float32).sum()/mask.sum(),mask.sum()

    # Verify that skipping discarded prompt logits preserves the loss.
    small=next(batches(encoded['train'],2,640))
    standard_loss,standard_tokens=default_loss(model,*small)
    efficient_loss,efficient_tokens=answer_loss(model,*small)
    mx.eval(standard_loss,efficient_loss,standard_tokens,efficient_tokens)
    equivalence={'standard_loss':standard_loss.item(),'answer_only_projection_loss':efficient_loss.item(),
        'absolute_loss_difference':abs(standard_loss.item()-efficient_loss.item()),
        'same_token_count':standard_tokens.item()==efficient_tokens.item()}
    assert equivalence['same_token_count'] and equivalence['absolute_loss_difference']<0.01,equivalence
    write_json(out/'loss_equivalence.json',equivalence)
    print(name,'LOSS CHECK',json.dumps(equivalence),flush=True)

    def valid_loss():
        return evaluate(model,encoded['valid'],batch_size=4,num_batches=-1,
            max_seq_length=640,loss=answer_loss,iterate_batches=batches)

    before_loss=valid_loss() if resume_adapter is None else None
    base_params=sum(v.size for _,v in tree_flatten(model.parameters()))
    model.freeze()
    lora={'rank':rank,'scale':2.0,'dropout':0.0,'keys':['self_attn.q_proj','self_attn.v_proj']}
    linear_to_lora_layers(model,len(model.layers),lora)
    trainable=tree_flatten(model.trainable_parameters())
    assert all(k.endswith(('lora_a','lora_b')) for k,_ in trainable)
    if resume_adapter is not None:
        weights=mx.load(str(Path(resume_adapter)/'adapters.safetensors'))
        expected=dict(trainable)
        assert set(weights)==set(expected)
        assert all(weights[k].shape==expected[k].shape for k in weights)
        model.load_weights(list(weights.items()),strict=False)
        mx.eval(model.parameters())
        before_loss=valid_loss()
    def fingerprint():
        return {k:hashlib.sha256(np.asarray(v.astype(mx.float32)).tobytes()).hexdigest()
                for k,v in tree_flatten(model.parameters()) if not k.endswith(('lora_a','lora_b'))}
    frozen_before=fingerprint()
    adapter=out/'adapter'
    adapter.mkdir(exist_ok=True)
    adapter_config={'fine_tune_type':'lora','num_layers':len(model.layers),'lora_parameters':lora}
    write_json(adapter/'adapter_config.json',adapter_config)
    steps=epochs*math.ceil(len(rows['train'])/4)
    optimizer_restarted=optimizer is None
    if optimizer is None:optimizer=optim.AdamW(learning_rate=2e-4)
    cfg={'name':name,'model':'Qwen/Qwen3-0.6B','rank':rank,'scale':2.0,
        'equivalent_alpha':2*rank,'labels_in_prompt':include_labels,'prompt':prompt,
        'seed':SEED,'epochs':epochs,'first_epoch':first_epoch,
        'total_epochs':first_epoch+epochs-1,'batch_size':4,'optimizer_steps':steps,
        'resume_adapter':str(resume_adapter) if resume_adapter is not None else None,
        'optimizer_restarted_at_this_stage':optimizer_restarted,
        'learning_rate':2e-4,'optimizer':'AdamW','max_sequence_cap':640,
        'actual_longest_sequence':max_sequence,'answer_width':answer_width,
        'base_parameters':base_params,'trainable_parameters':sum(v.size for _,v in trainable),
        'split_counts':{s:len(rs) for s,rs in rows.items()},
        'data_sha256':{s:hashlib.sha256((ORIGINAL/'data'/'splits'/f'{s}.jsonl').read_bytes()).hexdigest() for s in rows},
        'thinking':False,'generation':'greedy, 24 new tokens; exact match after whitespace stripping',
        'loss':'answer and end-token CE, vocabulary projection only at supervised positions',
        'device':mx.device_info()}
    write_json(out/'config.json',cfg)
    print(name,'CONFIG',json.dumps(cfg),flush=True)

    class Callback(TrainingCallback):
        def record(self,kind,info):
            with (out/'training_metrics.jsonl').open('a') as f:
                f.write(json.dumps(dict(kind=kind,**info))+'\n')
            print(name,kind,json.dumps(info),flush=True)
        def on_train_loss_report(self,info):self.record('train',info)
        def on_val_loss_report(self,info):self.record('valid',info)

    training_start=time.time()
    train(model,optimizer,encoded['train'],encoded['valid'],
        args=TrainingArgs(batch_size=4,iters=steps,val_batches=16,
            steps_per_report=20,steps_per_eval=308,steps_per_save=308,
            max_seq_length=640,adapter_file=str(adapter/'adapters.safetensors')),
        loss=answer_loss,iterate_batches=batches,training_callback=Callback())
    training_seconds=time.time()-training_start
    mx.savez(str(out/'optimizer.npz'),**{k:mx.array(v) for k,v in tree_flatten(optimizer.state)})
    model.eval()
    assert fingerprint()==frozen_before,'Frozen weights changed'
    after_loss=valid_loss()
    # Reload the saved adapter before measuring generated answers.
    del model
    gc.collect()
    mx.clear_cache()
    model,tok=load(str(MODEL),adapter_path=str(adapter))
    model.eval()
    records=[]
    with (out/'test_predictions.jsonl').open('w') as f:
        for i in range(0,len(rows['test']),64):
            part=rows['test'][i:i+64]
            result=batch_generate(model,tok,[prompt_ids(r) for r in part],max_tokens=24,
                completion_batch_size=8,prefill_batch_size=4)
            for row,pred in zip(part,result.texts):
                pred=pred.strip()
                record=dict(row,prediction=pred,correct=pred==row['label'])
                records.append(record)
                f.write(json.dumps(record)+'\n')
            f.flush()
            print(name,'TEST',len(records),len(rows['test']),sum(r['correct'] for r in records)/len(records),flush=True)
            mx.clear_cache()
    hits=Counter(r['label'] for r in records if r['correct'])
    counts=Counter(r['label'] for r in records)
    result={'name':name,'rank':rank,'scale':2.0,'labels_in_prompt':include_labels,
        'total_epochs':first_epoch+epochs-1,'additional_epochs_this_stage':epochs,
        'optimizer_restarted_at_this_stage':optimizer_restarted,
        'n':len(records),'correct':sum(r['correct'] for r in records),
        'accuracy':sum(r['correct'] for r in records)/len(records),
        'invalid_label_count':sum(r['prediction'] not in labels for r in records),
        'validation_token_loss_before':before_loss,'validation_token_loss_after':after_loss,
        'frozen_weights_unchanged':True,'saved_adapter_reloaded_for_test':True,
        'training_seconds':training_seconds,'total_seconds':time.time()-started,
        'peak_mlx_memory_gb':mx.get_peak_memory()/1e9,
        'per_class_accuracy':{l:hits[l]/counts[l] for l in labels}}
    write_json(out/'results.json',result)
    print(name,'DONE',json.dumps(result),flush=True)
    return optimizer


if __name__=='__main__':
    import argparse
    from mlx.utils import tree_unflatten
    parser=argparse.ArgumentParser(description="Train and evaluate a Qwen3 LoRA adapter.")
    parser.add_argument('--name',required=True)
    parser.add_argument('--rank',type=int,default=8)
    parser.add_argument('--labels',action='store_true')
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--first-epoch',type=int,default=1)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--optimizer-state',type=Path)
    args=parser.parse_args()
    if args.rank<1 or args.epochs<1 or args.first_epoch<1:parser.error('Rank and epochs must be positive.')
    if Path(args.name).name!=args.name:parser.error('--name must be a single directory name.')
    optimizer=None
    if args.optimizer_state:
        if not args.resume:parser.error('--optimizer-state requires --resume')
        optimizer=optim.AdamW(learning_rate=2e-4)
        optimizer.state=tree_unflatten(list(mx.load(str(args.optimizer_state)).items()))
    DEST.mkdir(exist_ok=True)
    run_variant(args.name,args.rank,args.labels,epochs=args.epochs,first_epoch=args.first_epoch,
                resume_adapter=args.resume,optimizer=optimizer)
