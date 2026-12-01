# Qwen3-0.6B LoRA and Jev on BANKING77

The best run reached **84.90% accuracy** with rank 8 and all 77 intent labels in the prompt. Doubling the rank alone barely changed the result. Two more epochs helped, but less than supplying the labels during training.

Out-of-the-box Jev scored **79.48%** without task-specific training or examples. At **64 concurrent requests**, it processed all 3,080 test messages in **7.32 seconds**.

![Results across all eight runs](figures/results.svg)

## Results

Every row uses the same 3,080 official test messages. Qwen is scored by exact match after removing surrounding whitespace. Jev is scored by the label returned by its Choice API.

| Model | Rank | Label list in prompt | Epochs | Correct | Accuracy | Invalid labels |
|---|---:|:---:|---:|---:|---:|---:|
| Base Qwen3-0.6B | — | No | — | 0 | 0.00% | 3,080 |
| Base Qwen3-0.6B | — | Yes | — | 707 | 22.95% | 1,029 |
| LoRA | 8 | No | 2 | 2,535 | 82.31% | 66 |
| LoRA | 16 | No | 2 | 2,540 | 82.47% | 110 |
| LoRA | 16 | No | 3 | 2,547 | 82.69% | 31 |
| LoRA | 16 | No | 4 | 2,577 | 83.67% | 46 |
| LoRA | 8 | Yes | 2 | **2,615** | **84.90%** | 3 |
| Jev 1.14, out of the box | — | Yes | — | 2,448 | 79.48% | 0 |

Going from rank 8 to 16 added five correct answers. Continuing rank 16 from two to four epochs added 37. Training rank 8 with the label list added 80 over the original rank-8 run and cut invalid outputs from 66 to 3.

The zero without a label list needs context: the base model returned `BANKING77` for every message. That measures failure to produce the required label vocabulary, not an inability to understand banking questions. Supplying the vocabulary raised the baseline to 22.95%, though it still invented labels such as `auto_top_up` instead of `automatic_top_up`.

## Jev, out of the box

Jev received the customer message as `state` and one `choice` question with all 77 intent names. Every option had a `null` description. No definitions or example answers were supplied, and no model weights were trained.

The instruction was:

```text
Classify the banking customer message into its BANKING77 intent. Select the single best matching intent from the supplied choices.
```

The returned choice is the option with the highest probability. The full request configuration is in [`results/jev_out_of_box/config.json`](results/jev_out_of_box/config.json), along with [all predictions](results/jev_out_of_box/predictions.jsonl). The accuracy and timing reported here come from the same full-test run of `jev-1.14.0`.

| Run | Inference time for 3,080 messages | Setup |
|---|---:|---|
| Qwen rank 8 with labels | ~11 minutes, estimated from prediction-file timestamps | Local Apple M4 |
| Jev, out of the box | **7.32 seconds**, directly timed including saving predictions | Hosted API, 64 concurrent requests |

Jev's mean request latency was 142 ms, with no API errors or retries. These timings compare the local M4 run with the hosted API.

![Inference time on the full test set](figures/inference-time.svg)

## Training

The task is to generate an intent name from a customer message. For example:

```text
Message: I ordered a card but it has not arrived. Help please!
Answer: card_arrival
```

| Setting | Value |
|---|---|
| Base model | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), unquantized BF16 |
| Dataset | [BANKING77](https://huggingface.co/datasets/PolyAI/banking77), 77 intents |
| Training / validation / test | 2,457 / 616 / 3,080 messages |
| LoRA targets | Query and value projections in all 28 transformer layers |
| Rank | 8 or 16 |
| Scale | 2 in every run; equivalent to alpha 16 at rank 8, alpha 32 at rank 16 |
| Trainable parameters | 1,146,880 at rank 8; 2,293,760 at rank 16 |
| Optimizer / learning rate | AdamW / 0.0002 |
| Batch size / seed | 4 / 42 |
| Decoding | Greedy, thinking disabled, at most 24 new tokens |
| Hardware | Apple M4, 16 GB unified memory, MLX |

The training set contains up to 32 examples per intent, sampled from the official training split. Eight per intent are reserved for validation. Two training messages duplicated held-out text and were removed. The official test set is unchanged. The exact splits are in [`data/splits/`](data/splits/); source hashes and sampling details are in [`data/manifest.json`](data/manifest.json).

Questions and correct answers are formatted with Qwen's chat template. Only the answer and end token contribute to loss. Original model weights stay frozen. All original weight tensors were checked before and after training.

The three- and four-epoch results continue the saved rank-16 adapter. These are single-seed runs. Small differences should not be treated as a general ranking of LoRA settings. The original run uses the standard full-position loss; later runs compute vocabulary logits only at supervised positions, with an equivalence check saved alongside each result.

![Training and validation losses](figures/learning-curves.svg)

The validation curves above use a fixed 64-message subset for progress checks. Final validation loss is measured on all 616 messages.

![Rank-16 results after additional epochs](figures/extra-epochs.svg)

## The prompt matters

The short prompt was:

```text
Classify the banking customer message into its BANKING77 intent. Return only the exact intent label, with no explanation.
Message: {customer_message}
```

The label-list version prepends `Allowed intent labels:` followed by all 77 names, one per line. The complete prompts are saved with each run, including [the label-list prompt](results/rank8_with_labels/prompt.txt). Each main test uses the prompt that adapter was trained with.

Adding the list only at inference did not fix the original short-prompt adapter. On the same 154 messages, its accuracy fell from 82.47% to 51.30%. A new adapter trained with the longer prompt performed better under that format.

![Prompt sensitivity on a fixed 154-message sample](figures/prompt-sensitivity.svg)

## Run it

Qwen training and inference require an Apple Silicon Mac. The Jev evaluation and saved-result analysis do not require a GPU.

```sh
git clone https://github.com/vishnugamini/qwen-lora-banking77.git
cd qwen-lora-banking77
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python scripts/download_model.py
```

The download pins Qwen to the revision used here. Set `QWEN_MODEL` to use an existing local copy. The base weights are not included in this repository.

Evaluate the base model with all labels, or the best saved adapter:

```sh
python scripts/evaluate.py --labels --output runs/base-with-labels
python scripts/evaluate.py --labels --adapter adapters/rank8_with_labels --output runs/adapter-with-labels
```

Train new adapters using the included data:

```sh
python scripts/train.py --name rank16 --rank 16
python scripts/train.py --name rank8-labels --rank 8 --labels
```

Continue the published rank-16 adapter for epoch 3, then retain the new optimizer state for epoch 4:

```sh
python scripts/train.py --name epoch3 --rank 16 --epochs 1 --first-epoch 3 --resume adapters/rank16_no_labels
python scripts/train.py --name epoch4 --rank 16 --epochs 1 --first-epoch 4 --resume runs/epoch3/adapter --optimizer-state runs/epoch3/optimizer.npz
```

To repeat the initial rank-8 experiment with its original loss implementation, run `python scripts/original_run.py`. New runs go into `runs/` and do not overwrite published results.

To run Jev, set `JEV_API_KEY` in your environment, then run:

```sh
python scripts/evaluate_jev.py --output runs/jev --concurrency 64
```

If the environment variable is absent, the script prompts for the key without echoing it. It does not save the key. A Jev-only environment needs `httpx2`, without the Qwen training dependencies.

## Check the numbers

```sh
python scripts/analyze.py
```

For a CPU-only environment, install just `numpy` and `matplotlib`. This rescores all 24,640 full-test predictions, checks that the runs use matching messages and labels, verifies the saved data hashes, and rebuilds every figure. It also writes paired bootstrap comparisons. Those intervals describe variation across test examples, not variation across training seeds.

- [`results/summary.csv`](results/summary.csv): the full-test results in one table.
- [`results/`](results/): configurations, prompts, losses, and every generated answer, including errors.
- [`adapters/`](adapters/): all five trained adapters, with rank and scale settings.
- [`scripts/`](scripts/): training, evaluation, model download, and figure generation.

BANKING77 is by Casanueva et al., [*Efficient Intent Detection with Dual Sentence Encoders*](https://aclanthology.org/2020.nlp4convai-1.5/) (2020).
