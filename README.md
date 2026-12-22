<div align="center">
  <h3>Learning to See from Chains of Thought<br>Selective Visual Updates for Multimodal Continual Pre-training</h3>
  <p><a href="https://github.com/AllSpark-Research"><strong>AllSpark Research</strong></a> · Official implementation</p>
  <p>
    <a href="https://arxiv.org/abs/2612.32767"><img src="https://img.shields.io/badge/arXiv-2612.32767-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.32767"></a>
    <a href="https://huggingface.co/AllSpark-Research/VS-Jev"><img src="https://img.shields.io/badge/Hugging%20Face-VS--Jev--2B-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="Download VS-Jev-2B weights on Hugging Face"></a>
    <a href="./training/train.sh"><img src="https://img.shields.io/badge/Training-Qwen3.5%209B%20%7C%2035B--A3B-17365D?style=for-the-badge" alt="Qwen3.5 9B and 35B-A3B training"></a>
    <a href="./data/"><img src="https://img.shields.io/badge/Data-100%20labeled%20examples-087F73?style=for-the-badge" alt="100 labeled examples"></a>
  </p>
  <p>
    <a href="https://arxiv.org/pdf/2612.32767">Paper (PDF)</a> ·
    <a href="#results">Results</a> ·
    <a href="#how-it-works">Method</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#training">Training</a> ·
    <a href="#offline-tagging">Offline tagging</a> ·
    <a href="#citation">Citation</a>
  </p>
</div>

**Which tokens in a long chain of thought should update the vision encoder?** Reading a value from a chart requires looking at the image. Computing a difference from two values already in the text may not. VS-CPT trains the language model on the full answer and uses a subset of tokens to update the vision encoder (ViT) and modality aligner.

Across eight multimodal benchmarks, VS-CPT improves mean accuracy over full-chain continual pre-training (CPT) by **2.69 percentage points on Qwen3.5-9B** and **1.77 points on Qwen3.5-35B-A3B**. About **12% of answer tokens** receive nonzero visual weights.

<p align="center">
  <img src="./figures/visual-weights.png" width="100%" alt="Chart reading and object counting examples comparing coarse masks, image sensitivity alone, and VS-CPT. VS-CPT assigns high visual weights to chart values and object colors.">
  <br>
  <em>Darker blue indicates a larger visual weight. In these examples, VS-CPT emphasizes chart values and object colors while down-weighting words such as “Let” and “Since” that also respond to image corruption.</em>
</p>

## Results

Mean pass@1 accuracy (%) across CountQA, OCRBench, VStarBench, RealWorldQA, MathVision, MMMU-Pro, OCR-Reasoning, and ChartMuseum. Gains are in percentage points (pp) over full-chain CPT. The last column gives the share of answer tokens with nonzero visual weights.

| Base model | Frozen ViT + aligner | Full-chain CPT | VS-CPT | Gain (pp) | Active tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 72.63 | 71.55 | **74.24** | **+2.69** | 12.81% |
| Qwen3.5-35B-A3B | 75.69 | 74.80 | **76.57** | **+1.77** | 11.03% |

After reinforcement learning, models initialized from VS-CPT still lead those initialized from full-chain CPT by **2.48 points on 9B** (76.47 vs. 73.99) and **1.96 points on 35B-A3B** (79.20 vs. 77.24). These results come from training on 5.25 million CPT trajectories. The 100 examples in this repository are for testing the pipeline.

<details>
<summary>ImageNet-1K results and training cost</summary>

Top-1 validation accuracy (%) with frozen ViT features extracted before the aligner. Each cell reports **kNN / ridge linear probe**.

| Base model | Before CPT | Full-chain CPT | VS-CPT |
| :--- | ---: | ---: | ---: |
| Qwen3.5-9B | 65.13 / 64.91 | 64.84 / 64.68 | **66.02 / 66.14** |
| Qwen3.5-35B-A3B | 61.49 / 64.01 | 60.84 / 63.89 | **61.98 / 64.53** |

The extra forward pass increases training time. On 16 NVIDIA B300 GPUs, the 9B run took 107.2 seconds per step versus 89.48 for full-chain CPT (+19.8%). Offline tagging took 16 hours on 32 H800 GPUs, with masks reused across runs.

</details>

## How it works

1. **Find visual spans offline.** [VS-Jev-2B](./inference/infer.py) scores each token in a reasoning trace and marks spans that describe visual evidence.
2. **Measure image sensitivity online.** The student predicts the next token twice with the same text prefix, once with the original image and once with RGB noise. At candidate positions, the [training plugin](./training/runtime/plugin_visual_reading_online_js.py) measures Jensen–Shannon (JS) divergence between the two full-vocabulary distributions.
3. **Route the updates.** The LLM receives uniform cross-entropy supervision on every valid answer token. The ViT and aligner receive the same losses scaled by detached visual weights. Both objectives use the total number of supervised answer tokens as their denominator.

<details>
<summary>Visual weights and runtime defaults</summary>

For candidate mask $m_t$ and JS divergence $d_t$, the default weight is

$$
w_t = m_t \tanh\left(\frac{\max(d_t - 0.001, 0)}{0.01}\right).
$$

The runtime excludes the first lexical word of each sentence or line from the candidate mask. Set `VISUAL_JS_THRESHOLD`, `VISUAL_JS_TEMPERATURE`, and `VISUAL_JS_LAMBDA` to change the threshold, temperature, and overall multiplier (default `1`). See the [9B](./training/runtime/9b/online_js_core.py) and [35B-A3B](./training/runtime/35b/online_js_core.py) implementations.

</details>

## Quick start

This repository includes VS-Jev-2B inference code, training code for both Qwen3.5 variants, and 100 labeled examples with images. **You can check the data without a GPU or model weights.**

Run these commands from the repository root. The CPU check validates the [bundled JSONL](./data/toy100.jsonl), resolves local images relative to the JSONL file, and checks the annotated reasoning hashes.

```bash
python3 -m pip install tqdm
python3 inference/infer.py --check-data
```

Expected summary

```json
{"samples": 100, "blocks": 100, "check_data_only": true}
```

| To run | What you need |
| :--- | :--- |
| [Train on the examples](#training) | A local Qwen3.5 Base checkpoint and a B300 training environment. The examples already contain labels, so you can skip offline tagging. |
| [Score new traces](#offline-tagging) | A CUDA inference environment, the [Qwen3.5-2B backbone and processor](https://huggingface.co/Qwen/Qwen3.5-2B), and the [VS-Jev-2B weights](https://huggingface.co/AllSpark-Research/VS-Jev). |

The full CPT corpus, trained 9B and 35B-A3B checkpoints, and RL and benchmark evaluation pipelines are outside this release. Use separate environments for training and inference. Their requirements pin different versions of Transformers.

## Training

The [launcher](./training/train.sh) starts from a local Base checkpoint. Each example below runs **two training steps** by default.

| Variant | Model directory to supply | Default hardware | Extra dependency |
| :--- | :--- | :--- | :--- |
| `9b` | [Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | 1 × B300 | — |
| `35b` | [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | 8 × B300 on one node, EP8 | DeepEP v1.2.1 with a matching `deep_ep_cpp` extension |

> [!WARNING]
> The three setup scripts modify installed Transformer Engine and MS-Swift files in place. Run them in a dedicated training container with compatible CUDA, PyTorch 2.10, torchvision, Transformer Engine 2.12, and FlashAttention 2 already installed.

```bash
python -m pip install -r training/requirements.txt
chmod +x training/runtime/rank_python.sh
python training/setup/patch_te_sm103.py
python training/setup/patch_bf16.py
python training/setup/patch_decentralize.py
```

Choose one run and replace the model path with your local directory.

```bash
# Dense, one GPU
MODEL=/path/to/Qwen3.5-9B-Base bash training/train.sh 9b

# Mixture of experts, eight GPUs
MODEL=/path/to/Qwen3.5-35B-A3B-Base bash training/train.sh 35b
```

The launcher creates a deterministic 90/10 split in a temporary directory and resolves image paths for Swift. The default output directories are `outputs/9b` and `outputs/35b`. The launcher logs to TensorBoard and disables evaluation by default.

<details>
<summary>Custom data, batch sizes, and multi-node training</summary>

To inspect the training format, generate the split in a new or empty directory.

```bash
python training/prepare_toy.py outputs/example-split
```

For your own data, supply both JSONL files. Each row needs `messages` and a `label_record` matching the [example records](./data/toy100.jsonl). Keep reasoning offsets, SHA-256 hashes, and contiguous annotation segments aligned with the original assistant text. Use image paths accessible to all workers. The [loader](./training/runtime/weight_core.py) checks these fields.

```bash
MODEL=/path/to/Qwen3.5-9B-Base \
TRAIN_DATA=/path/to/train.jsonl VAL_DATA=/path/to/val.jsonl \
OUTPUT_DIR=outputs/custom-9b TRAIN_ITERS=100 \
bash training/train.sh 9b
```

- `MBS` defaults to 1. `GBS` defaults to the world size times `MBS` and must be a positive multiple of that product.
- `MAX_LENGTH` defaults to 65,536 and `PACKING` to `false`. Set `SAVE_STEPS` to control checkpoint frequency (default 2).
- For multiple nodes, set `NNODES`, `NODE_RANK`, `NPROC_PER_NODE`, and `MASTER_ADDR` on each node. The 35B-A3B world size must be a multiple of eight.

</details>

## Offline tagging

[AllSpark-Research/VS-Jev](https://huggingface.co/AllSpark-Research/VS-Jev) provides the **VS-Jev-2B delta weights** from step 1413. They include the LoRA adapters, visual merger, and decision head. The [Qwen3.5-2B backbone and processor](https://huggingface.co/Qwen/Qwen3.5-2B) are downloaded separately.

**1. Download the tagger and backbone.** From the repository root, use a dedicated environment with CUDA-enabled PyTorch and torchvision. Skip the Qwen download if you already have the matching backbone and processor locally.

```bash
python -m pip install -r inference/requirements.txt huggingface_hub
hf download AllSpark-Research/VS-Jev checkpoint.pt config.json manifest.json \
  --local-dir models/vs-jev-2b
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
```

**2. Run a short inference check.** Pass the directory containing `checkpoint.pt` to `--checkpoint`. The [loader](./inference/vendor/train/common/runtime.py) verifies the checkpoint's SHA-256 against `manifest.json` before loading it. The downloaded `config.json` takes precedence over the [bundled configuration](./inference/vs_jev_2b.json).

```bash
python inference/infer.py \
  --model models/Qwen3.5-2B \
  --checkpoint models/vs-jev-2b \
  --input data/toy100.jsonl --output outputs/jev-test.jsonl \
  --limit 1 --token-limit 16 --self-test
```

This scores up to 16 tokens in the first example and compares cached and direct predictions at the first and last queried positions. Remove both limits for a full pass and choose a fresh `--output` path on each run.

For new inputs, use one JSON object per line with `question`, `trace`, and an `images` list of local paths. Each output block includes token probabilities, character offsets, and merged `visual_reading_spans` at the default threshold of 0.5.

> [!NOTE]
> The tagger writes predictions. Before training on new traces, map the spans back to the assistant text and construct the complete `label_record` shown in the bundled examples. The trainer cannot read prediction JSONL directly.

## Citation

If you use VS-CPT in your research, please cite [our paper](https://arxiv.org/abs/2612.32767).

```bibtex
@misc{xie2026learningchainsthoughtselective,
  title = {Learning to See from Chains of Thought: Selective Visual Updates for Multimodal Continual Pre-training},
  author = {Jiancong Xie and Shijun Wan and Jiaohao Xu and Yahui Liu and Fan Gao and Hui Zhang and Dongyang Ma and Jiaqi Feng and Hongxiang Jiang and Qixiong Wang and Xi Xiang and Maofei Que and Yuedong Yang and Mu Chuan},
  year = {2026},
  eprint = {2612.32767},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.32767},
}
```
