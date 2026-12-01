"""Rescore saved predictions and regenerate the published tables and figures."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import ROOT, read_jsonl, write_json

NAMES=['baseline_no_labels','baseline_with_labels','rank8_no_labels','rank16_no_labels','epoch3','epoch4','rank8_with_labels','jev_out_of_box']
DISPLAY=['Qwen base · no label list','Qwen base · label list','Qwen rank 8 · 2 epochs','Qwen rank 16 · 2 epochs','Qwen rank 16 · 3 epochs','Qwen rank 16 · 4 epochs','Qwen rank 8 · 2 epochs · label list','Jev 1.14 · out of the box']
BLUE='#3559b7';ORANGE='#bd642b';GRAY='#9ba4af';INK='#202936';GRID='#e4e8ed'

def save(fig,name):
    fig.savefig(ROOT/'figures'/f'{name}.svg',facecolor='white',bbox_inches='tight',metadata={'Date':None})
    svg=ROOT/'figures'/f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=200,facecolor='white',bbox_inches='tight')
    plt.close(fig)

def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=GRID,lw=.7)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=8)

def main():
    data={s:read_jsonl(ROOT/'data/splits'/f'{s}.jsonl') for s in ['train','valid','test']}
    assert [len(data[s]) for s in ['train','valid','test']]==[2457,616,3080]
    labels=json.loads((ROOT/'data/manifest.json').read_text())['labels']
    train_text={r['text'].strip().lower() for r in data['train']}
    assert not any(r['text'].strip().lower() in train_text for r in data['valid']+data['test'])
    assert not ({r['source_index'] for r in data['train']} & {r['source_index'] for r in data['valid']})
    records={};metrics={}
    for name in NAMES:
        rows=read_jsonl(ROOT/'results'/name/'predictions.jsonl')
        m=json.loads((ROOT/'results'/name/'metrics.json').read_text())
        assert len(rows)==3080
        assert all((a['text'],a['label'],a['source_index'])==(b['text'],b['label'],b['source_index']) for a,b in zip(rows,data['test']))
        assert sum(r['prediction'].strip()==r['label'] for r in rows)==m['correct']
        assert sum(r['prediction'] not in labels for r in rows)==m['invalid_label_count']
        assert all(r['correct']==(r['prediction']==r['label']) for r in rows)
        assert abs(m['accuracy']-m['correct']/3080)<1e-12
        if m['rank'] is not None:
            assert m['frozen_weights_unchanged']
            cfg=json.loads((ROOT/'results'/name/'config.json').read_text())
            if 'data_sha256' in cfg:
                assert all(hashlib.sha256((ROOT/'data/splits'/f'{s}.jsonl').read_bytes()).hexdigest()==cfg['data_sha256'][s] for s in data)
            if m['labels_in_prompt']:
                prompt=(ROOT/'results'/name/'prompt.txt').read_text()
                assert all(label in prompt.splitlines() for label in labels)
        records[name]=rows;metrics[name]=m
    paired=[]
    for name in NAMES[3:]:
        delta=np.array([int(b['correct'])-int(a['correct']) for a,b in zip(records['rank8_no_labels'],records[name])])
        rng=np.random.default_rng(42)
        boot=[100*rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(5000)]
        paired.append(dict(run=name,reference='rank8_no_labels',gain_percentage_points=100*delta.mean(),
            corrected=int((delta==1).sum()),regressed=int((delta==-1).sum()),
            paired_bootstrap_95_percent_interval=np.percentile(boot,[2.5,97.5]).tolist(),
            resamples=5000,seed=42))
    write_json(ROOT/'results/paired_comparisons.json',paired)
    with (ROOT/'results/summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['run','rank','scale','epochs','labels_in_prompt','correct','total','accuracy_percent','invalid_labels','validation_token_loss'])
        for n in NAMES:
            m=metrics[n];w.writerow([n,m['rank'],m['scale'],m['total_epochs'],m['labels_in_prompt'],m['correct'],3080,100*m['accuracy'],m['invalid_label_count'],m.get('validation_token_loss_after','')])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,'axes.labelcolor':INK,
        'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'none','svg.hashsalt':'qwen-banking77','axes.titlesize':14})
    fig=plt.figure(figsize=(13.7,6.8),layout='constrained')
    gs=fig.add_gridspec(1,2,width_ratios=[4.4,1.35],wspace=.08)
    ax=fig.add_subplot(gs[0]);side=fig.add_subplot(gs[1])
    colors=[GRAY,GRAY,BLUE,BLUE,BLUE,BLUE,ORANGE,'#168273']
    y=np.arange(len(NAMES))
    vals=[100*metrics[n]['accuracy'] for n in NAMES]
    ax.barh(y,vals,height=.57,color=colors)
    ax.scatter([0],[0],color=GRAY,s=22,zorder=4)
    for i,v in enumerate(vals):ax.text(v+1.2,i,f'{v:.2f}%',va='center',fontsize=11,fontweight='bold')
    ax.set(yticks=y,yticklabels=DISPLAY,xlim=(0,103),ylim=(7.7,-.9),xlabel='Exact-label accuracy')
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_xticks([0,20,40,60,80,100]);style(ax)
    side.set(xlim=(0,1),ylim=(7.7,-.9));side.axis('off')
    side.text(.05,-.62,'Correct / 3,080',fontsize=10,color='#626c78')
    side.text(.77,-.62,'Invalid',fontsize=10,color='#626c78',ha='center')
    for i,n in enumerate(NAMES):
        side.text(.05,i,f"{metrics[n]['correct']:,}",va='center')
        side.text(.77,i,f"{metrics[n]['invalid_label_count']:,}",va='center',ha='center')
    fig.suptitle('Qwen3-0.6B and Jev on BANKING77',x=.01,ha='left',fontsize=20,fontweight='bold')
    fig.supxlabel('All 3,080 official test messages · exact label match',fontsize=10,color='#626c78')
    save(fig,'results')

    timing=json.loads((ROOT/'results/inference_timing.json').read_text())
    qseconds=timing['qwen_rank8_with_labels']['estimated_test_wall_seconds']
    jseconds=timing['jev_out_of_box']['total_seconds']
    fig,ax=plt.subplots(figsize=(12,3.5),layout='constrained')
    ax.barh([1,0],[qseconds,jseconds],height=.55,color=[ORANGE,'#168273'])
    ax.text(qseconds+10,1,f'~{qseconds:.0f} s',va='center',fontweight='bold')
    ax.text(jseconds+10,0,f'{jseconds:.2f} s',va='center',fontweight='bold')
    ax.set(yticks=[1,0],yticklabels=['Qwen LoRA · local M4 (estimated)','Jev API · 64 concurrent requests'],
        xlim=(0,750),xlabel='Elapsed time (seconds)',title='Inference on all 3,080 test messages')
    style(ax)
    save(fig,'inference-time')

    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
    for name,color,label in [('rank8_no_labels',GRAY,'Rank 8 · no labels'),('rank16_no_labels',BLUE,'Rank 16 · no labels'),('rank8_with_labels',ORANGE,'Rank 8 · labels')]:
        rows=read_jsonl(ROOT/'results'/name/'training_metrics.jsonl')
        tr=[m for m in rows if m['kind']=='train'];va=[m for m in rows if m['kind']=='valid']
        if name=='rank16_no_labels':
            for extra,offset in [('epoch3',1230),('epoch4',1845)]:
                added=read_jsonl(ROOT/'results'/extra/'training_metrics.jsonl')
                tr.extend(dict(m,iteration=m['iteration']+offset) for m in added if m['kind']=='train')
                va.extend(dict(m,iteration=m['iteration']+offset) for m in added if m['kind']=='valid')
        axes[0].plot([m['iteration']/615 for m in tr],[m['train_loss'] for m in tr],color=color,label=label,lw=1.8)
        axes[1].plot([m['iteration']/615 for m in va],[m['val_loss'] for m in va],'o-',color=color,label=label,lw=1.8,ms=4)
    for ax,title in zip(axes,['Training loss · reporting-window averages','Validation loss · fixed 64-example subset']):
        ax.set(xlabel='Epoch',ylabel='Answer-token cross-entropy',yscale='log',title=title,xticks=[0,1,2,3,4])
        ax.grid(color=GRID,lw=.6)
        for spine in ax.spines.values():spine.set_visible(False)
    axes[0].legend(frameon=False,fontsize=9)
    save(fig,'learning-curves')

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    stage=['rank16_no_labels','epoch3','epoch4'];acc=[100*metrics[n]['accuracy'] for n in stage]
    axes[0].plot([2,3,4],acc,'o-',color=BLUE,lw=2,ms=7)
    for x,v in zip([2,3,4],acc):axes[0].annotate(f'{v:.2f}%',(x,v),xytext=(0,12),textcoords='offset points',ha='center',fontweight='bold')
    axes[0].set(ylim=(81,85),ylabel='Exact-label test accuracy (%)',title='Rank 16 · no label list')
    axes[1].plot([2,3,4],[metrics[n]['validation_token_loss_after'] for n in stage],'o-',color=BLUE,lw=2,ms=7)
    axes[1].set(ylim=(.12,.17),ylabel='Answer-token cross-entropy',title='Full validation set · 616 messages')
    for ax in axes:
        ax.set(xlabel='Total epochs',xticks=[2,3,4]);ax.grid(color=GRID,lw=.6)
        for spine in ax.spines.values():spine.set_visible(False)
    save(fig,'extra-epochs')

    ids={r['source_index'] for r in read_jsonl(ROOT/'results/controls/label_control_baseline_predictions.jsonl')}
    old=read_jsonl(ROOT/'results/controls/label_control_lora_predictions.jsonl')
    oldbase=read_jsonl(ROOT/'results/controls/label_control_baseline_predictions.jsonl')
    vals=[100*sum(r['correct'] for r in records['rank8_no_labels'] if r['source_index'] in ids)/154,
          100*sum(r['correct'] for r in old)/154,
          100*sum(r['correct'] for r in records['rank8_with_labels'] if r['source_index'] in ids)/154]
    fig,ax=plt.subplots(figsize=(11,3.8),layout='constrained')
    names=['Trained without list → tested without list','Trained without list → tested with list','Trained with list → tested with list']
    ax.barh(range(3),vals,color=[BLUE,GRAY,ORANGE],height=.55)
    for i,v in enumerate(vals):ax.text(v+1,i,f'{v:.2f}%',va='center',fontweight='bold')
    ax.set(yticks=range(3),yticklabels=names,xlim=(0,103),ylim=(2.6,-.6),xlabel='Exact-label accuracy',title='Prompt change · same 154 test messages · rank 8')
    ax.xaxis.set_major_formatter(PercentFormatter());style(ax)
    save(fig,'prompt-sensitivity')
    write_json(ROOT/'results/verification.json',{'verified_full_test_runs':len(NAMES),'messages_per_run':3080,
        'matching_messages_and_labels':True,'counts_rescored':True,'no_train_text_overlap_with_heldout':True,
        'note':'Computed from published records; not a rerun of model inference.'})
    print('Verified eight full-test runs, all metric counts, matching records and data hashes. Figures regenerated.')

if __name__=='__main__':main()
