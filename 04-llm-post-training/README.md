# Assignment 4 — LLM Post-Training: Full Fine-Tuning, Q-LoRA SFT and DPO

[Notebook](assignment_4.ipynb)

An experimental comparison of three post-training pipelines, built with Hugging Face **Transformers**, **PEFT**
and **TRL**.

## Part I: Full fine-tuning (FFT)
Full fine-tuning of a small encoder, **XLM-RoBERTa-base**, with a language-modelling head (2 epochs, learning rate 5e-5).

## Part II: Parameter-efficient fine-tuning — SFT with Q-LoRA
Teaching **Qwen2-1.5B-Instruct** to write Python code using `flytech/python-codes-25k`:
- Examples formatted with the model's chat template.
- **4-bit NF4 quantization** (bitsandbytes) of the base model, then **LoRA adapters** (r = 16, α = 32).
- **Completion-only data collator**, so the loss is computed only on the answer tokens, not the prompt.
- Trained with `SFTTrainer`, adapter saved and checked with an inference test.

## Part III: Alignment with Direct Preference Optimization (DPO)
- Preference pairs (chosen vs rejected answers) from `jondurbin/truthy-dpo-v0.1`.
- Starting from the SFT model, trained with TRL's `DPOTrainer` to prefer the chosen responses, without a
  separate reward model.
- Before/after comparisons on test prompts.
