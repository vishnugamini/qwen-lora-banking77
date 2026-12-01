"""Reproduce the initial rank-8 run with the original full-position loss."""
import json, hashlib, math, time
from collections import Counter
from pathlib import Path
from common import ROOT as PROJECT, MODEL, PROMPT, SEED, read_jsonl, write_json
ROOT=PROJECT/'runs'/'original_rank8'
DATA=PROJECT/'data'/'splits'
def run():
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.tuner.trainer import train, evaluate, TrainingArgs
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.utils import linear_to_lora_layers

    started = time.time()
    mx.random.seed(SEED)
    np.random.seed(SEED)
    rows = {s: read_jsonl(DATA / f"{s}.jsonl") for s in ["train", "valid", "test"]}
    model, tok, config = load(str(MODEL), return_config=True)
    model.eval()

    def prompt_ids(row):
        return tok.apply_chat_template([{"role": "user", "content": PROMPT + row["text"]}],
                                      tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False, return_dict=False)

    def encode(row):
        p = prompt_ids(row)
        # Explicitly preserve the exact inference prefix, including Qwen's empty
        # thinking block. Only answer + im_end tokens are supervised.
        a = tok.encode(row["label"] + "<|im_end|>", add_special_tokens=False)
        return p + a, len(p)

    encoded = {s: [encode(r) for r in rs] for s, rs in rows.items()}
    write_json(ROOT / "tokenization_example.json", {
        "text": rows["train"][0]["text"], "target": rows["train"][0]["label"],
        "input_ids": encoded["train"][0][0], "prompt_length": encoded["train"][0][1],
        "tokens": [tok.decode([i]) for i in encoded["train"][0][0]],
        "loss_mask": [0]*encoded["train"][0][1] + [1]*(len(encoded["train"][0][0])-encoded["train"][0][1]),
    })

    def batches(dataset, batch_size, max_seq_length, loop=False, **kwargs):
        rng = np.random.default_rng(SEED)
        while True:
            indices = rng.permutation(len(dataset)) if loop else np.arange(len(dataset))
            for start in range(0, len(indices), batch_size):
                items = [dataset[int(i)] for i in indices[start:start+batch_size]]
                width = max(len(x[0]) for x in items)
                assert width <= max_seq_length, (width, max_seq_length)
                padded = np.zeros((len(items), width), dtype=np.int32)
                lengths = []
                for j, (ids, offset) in enumerate(items):
                    padded[j, :len(ids)] = ids
                    lengths.append((offset, len(ids)-1))
                # Right padding is already in the causal future of real tokens.
                # lengths separately mask prompts and padding out of the loss.
                yield mx.array(padded), mx.array(lengths)
            if not loop:
                break

    def loss_eval():
        return evaluate(model, encoded["valid"], batch_size=4, num_batches=-1,
                        max_seq_length=256, iterate_batches=batches)

    def predictions(name, subset="test"):
        model.eval()
        rs = rows[subset]
        predictions_path = ROOT / f"{name}_{subset}_predictions.jsonl"
        existing = read_jsonl(predictions_path) if predictions_path.exists() else []
        with predictions_path.open("a") as f:
            for start in range(len(existing), len(rs), 64):
                part = rs[start:start+64]
                generated = batch_generate(model, tok, [prompt_ids(r) for r in part],
                    max_tokens=24, completion_batch_size=8, prefill_batch_size=4)
                for r, output in zip(part, generated.texts):
                    prediction = output.strip()
                    result = dict(r, prediction=prediction, correct=prediction == r["label"])
                    existing.append(result)
                    f.write(json.dumps(result) + "\n")
                f.flush()
                print(f"{name} {subset}: {len(existing)}/{len(rs)}, accuracy={sum(r['correct'] for r in existing)/len(existing):.4f}", flush=True)
                mx.clear_cache()
        labels = sorted({r["label"] for r in rs})
        counts = Counter(r["label"] for r in rs)
        correct = Counter(r["label"] for r in existing if r["correct"])
        metric = {"n": len(existing), "correct": sum(r["correct"] for r in existing),
                  "accuracy": sum(r["correct"] for r in existing)/len(existing),
                  "macro_accuracy": sum(correct[l]/counts[l] for l in labels)/len(labels),
                  "invalid_label_count": sum(r["prediction"] not in labels for r in existing),
                  "per_class_accuracy": {l: correct[l]/counts[l] for l in labels}}
        write_json(ROOT / f"{name}_{subset}_metrics.json", metric)
        return metric

    baseline_loss = loss_eval()
    print("BASELINE VALID LOSS", baseline_loss, flush=True)
    baseline = predictions("baseline")

    total_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    model.freeze()
    lora = {"rank": 8, "scale": 2.0, "dropout": 0.0,
            "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
    linear_to_lora_layers(model, len(model.layers), lora)
    trainable = tree_flatten(model.trainable_parameters())
    assert all(k.endswith(("lora_a", "lora_b")) for k, _ in trainable)
    n_trainable = sum(v.size for _,v in trainable)
    frozen_before = {k: hashlib.sha256(np.asarray(v.astype(mx.float32)).tobytes()).hexdigest()
                     for k,v in tree_flatten(model.parameters()) if not k.endswith(("lora_a", "lora_b"))}
    adapter_dir = ROOT / "adapter"
    adapter_dir.mkdir(exist_ok=True)
    adapter_config = {"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora}
    write_json(adapter_dir / "adapter_config.json", adapter_config)
    epochs, batch_size = 2, 4
    iters = epochs * math.ceil(len(rows["train"])/batch_size)
    experiment_config = {"model": "Qwen/Qwen3-0.6B", "seed": SEED,
        "epochs": epochs, "batch_size": batch_size, "optimizer_steps": iters,
        "learning_rate": 2e-4, "optimizer": "AdamW", "max_seq_length":256,
        "base_parameters": total_params, "trainable_parameters": n_trainable,
        "trainable_percent": 100*n_trainable/total_params,
        "adapter": adapter_config, "thinking":False, "prompt": PROMPT,
        "label_inventory_in_prompt": False, "evaluation":"greedy exact match after whitespace stripping; max 24 new tokens",
        "device": mx.device_info(), "sequence_lengths":{s:{"min":min(len(x[0]) for x in es),"max":max(len(x[0]) for x in es)} for s,es in encoded.items()}}
    write_json(ROOT / "config.json", experiment_config)
    print("TRAINING CONFIG", json.dumps(experiment_config), flush=True)

    class Callback(TrainingCallback):
        def on_train_loss_report(self, info):
            with (ROOT / "training_metrics.jsonl").open("a") as f:
                f.write(json.dumps(dict(kind="train", **info)) + "\n")
            print("TRAIN", json.dumps(info), flush=True)
        def on_val_loss_report(self, info):
            with (ROOT / "training_metrics.jsonl").open("a") as f:
                f.write(json.dumps(dict(kind="valid", **info)) + "\n")
            print("VALID", json.dumps(info), flush=True)

    optimizer = optim.AdamW(learning_rate=2e-4)
    train_start = time.time()
    train(model, optimizer, encoded["train"], encoded["valid"],
        args=TrainingArgs(batch_size=batch_size, iters=iters, val_batches=16,
            steps_per_report=20, steps_per_eval=308, steps_per_save=308,
            max_seq_length=256, adapter_file=str(adapter_dir / "adapters.safetensors")),
        iterate_batches=batches, training_callback=Callback())
    training_seconds = time.time()-train_start
    model.eval()
    frozen_after = {k: hashlib.sha256(np.asarray(v.astype(mx.float32)).tobytes()).hexdigest()
                    for k,v in tree_flatten(model.parameters()) if not k.endswith(("lora_a", "lora_b"))}
    assert frozen_before == frozen_after, "Frozen weights changed!"
    tuned_loss = loss_eval()
    tuned = predictions("lora")

    # Verify the merge against adapter inference on a fixed probe sequence.
    probe = mx.array([prompt_ids(rows["valid"][0])])
    adapter_logits = model(probe)[:, -1, :].astype(mx.float32)
    mx.eval(adapter_logits)
    fused = [(n, m.fuse()) for n,m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused))
    merged_logits = model(probe)[:, -1, :].astype(mx.float32)
    mx.eval(merged_logits)
    merge_check = {"max_abs_logit_difference":mx.max(mx.abs(adapter_logits-merged_logits)).item(),
        "same_next_token":mx.argmax(adapter_logits).item()==mx.argmax(merged_logits).item(),
        "fused_layers": len(fused), "note":"BF16 rounding can prevent bitwise equality; one fixed validation probe"}
    write_json(ROOT / "merge_check.json", merge_check)
    results = {"baseline":baseline, "lora":tuned,
        "validation_token_loss_before":baseline_loss,"validation_token_loss_after":tuned_loss,
        "accuracy_gain_percentage_points":100*(tuned["accuracy"]-baseline["accuracy"]),
        "frozen_weights_unchanged":frozen_before==frozen_after,
        "training_seconds":training_seconds,"total_seconds":time.time()-started,
        "peak_memory_gb":mx.get_peak_memory()/1e9, "merge_check":merge_check}
    write_json(ROOT / "results.json", results)
    print("DONE", json.dumps(results), flush=True)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=False)
    run()
