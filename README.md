# LLM Post-Training & Fine-Tuning (Self-Learner Series)

A hands-on series of Jupyter notebooks taking you from a raw pretrained base model to modern post-training techniques — **SFT**, **LoRA / QLoRA**, **DPO**, **RLVR / GRPO**, and **Evaluation & Merging**.

Every notebook follows the same learning pattern:
1. **Intuition & math** in plain language.
2. **From-scratch PyTorch implementation** so nothing is a black box.
3. **Production tooling equivalent** (`transformers`, `peft`, `trl`).
4. **Laptop-friendly defaults** using `HuggingFaceTB/SmolLM2-135M` (~270 MB) with automatic `cuda` / `mps` (Apple Silicon) / `cpu` detection.

## Quickstart (with `uv`)

```bash
# 1. Install dependencies and create .venv
uv sync

# 2. Launch JupyterLab
uv run jupyter lab
```

> **Optional (NVIDIA/CUDA GPUs only):** to install `bitsandbytes` for 4-bit QLoRA:
> ```bash
> uv sync --extra qlora
> ```

## Curriculum

| # | Notebook | What You'll Build & Learn |
|---|---|---|
| 01 | [01_setup_and_chat_templates.ipynb](notebooks/01_setup_and_chat_templates.ipynb) | Hardware/dtype check, base vs. instruct behavior, special tokens, `apply_chat_template`, and assistant-only `-100` loss masking. |
| 02 | [02_sft_from_scratch.ipynb](notebooks/02_sft_from_scratch.ipynb) | Shifted next-token cross-entropy loss, gradient accumulation, cosine LR warmup, full SFT loop from scratch, and `trl.SFTTrainer`. |
| 03 | [03_lora_and_qlora.ipynb](notebooks/03_lora_and_qlora.ipynb) | Memory math, `LoRALinear` from scratch, merge equivalence check, `peft` fine-tuning, saving tiny adapters, and QLoRA concepts. |
| 04 | [04_dpo_preference_alignment.ipynb](notebooks/04_dpo_preference_alignment.ipynb) | Masked sequence log-probs, DPO loss & implicit reward margins from scratch, cached reference log-probs, and `trl.DPOTrainer`. |
| 05 | [05_rlvr_grpo_reasoning.ipynb](notebooks/05_rlvr_grpo_reasoning.ipynb) | Verifiable reward functions, group-relative advantages, Schulman k3 KL estimator, mini end-to-end GRPO loop, and `trl.GRPOTrainer`. |
| 06 | [06_evaluation_and_merging.ipynb](notebooks/06_evaluation_and_merging.ipynb) | Held-out perplexity (forgetting canary), exact-match side-by-side table, `merge_and_unload()` equivalence, export formats, and next steps. |

## Project Layout

```text
llm_post_training/
├── .python-version      # Pins Python 3.13 for broad ML package compatibility
├── pyproject.toml       # uv project metadata and dependencies
├── README.md
└── notebooks/
    ├── 01_setup_and_chat_templates.ipynb
    ├── 02_sft_from_scratch.ipynb
    ├── 03_lora_and_qlora.ipynb
    ├── 04_dpo_preference_alignment.ipynb
    ├── 05_rlvr_grpo_reasoning.ipynb
    └── 06_evaluation_and_merging.ipynb
```

## Tips for Self-Learners
- Run notebooks in order (`01` → `06`). Notebook `06` can optionally merge the LoRA adapter saved by Notebook `03`.
- On **Apple Silicon (Mac)**, PyTorch automatically uses `mps` (`torch.float32` is used by default for small models to maximize numerical stability).
- First run of a notebook will download `SmolLM2-135M` (~270 MB) from Hugging Face and cache it locally in `~/.cache/huggingface/`.
- When you're ready to scale up, swap `MODEL_ID` to `Qwen/Qwen2.5-0.5B` or `Qwen/Qwen2.5-1.5B` (or `Qwen/Qwen2.5-7B` on a GPU).
