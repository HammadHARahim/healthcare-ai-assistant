# Project Specification: Healthcare Information AI Assistant (Decoder-Only Transformer)

**Author / Owner:** Hammad Rahim  
**Environment:** Google Colab (T4 GPU) → Hugging Face Hub → GitHub → Streamlit Community Cloud  
**Status:** Reviewed & Ready for Implementation  

---

## 1. Scenario & Objective

Build, fine-tune, publish, and publicly deploy a **decoder-only causal language model (CLM)** that generates useful, domain-appropriate responses to user healthcare information queries.

### Safety & Scope Boundary
- The assistant provides **general healthcare information only** and is **not** a substitute for professional medical advice, diagnosis, or treatment.
- Both the Hugging Face model card (`README.md`) and the Streamlit UI (`app.py`) must display a clear medical disclaimer.

### Required Exam Deliverables
1. **Training Notebook (`training_notebook.ipynb`)** — Executed end-to-end on Google Colab with visible outputs (dataset inspection, training/validation metrics, and Hub load verification).
2. **Hugging Face Model Repository Link** — Public repo containing fine-tuned weights, tokenizer, configuration files, and a complete model card.
3. **GitHub Repository Link** — Public repo containing `app.py`, `requirements.txt`, `training_notebook.ipynb`, `README.md`, and `.gitignore`.
4. **Deployed Streamlit Application Link** — Publicly accessible web app deployed from the GitHub repo that loads the fine-tuned model directly from Hugging Face Hub and answers user prompts.

---

## 2. System Architecture & Engineering Decisions

```text
[Public Healthcare Dataset (HF)]
              │
              ▼
[Google Colab T4 GPU: training_notebook.ipynb]
  1. Load, inspect, clean & subsample (3,000 rows)
  2. Format with shared CLM prompt template + EOS token
  3. Tokenize (GPT-2 tokenizer, pad_token = eos_token, max_length = 256)
  4. Fine-tune gpt2 (3 epochs, fp16, Trainer + CLM DataCollator)
  5. Evaluate validation loss & perplexity + base vs. fine-tuned comparison
              │
              ▼  push_to_hub() + model card
[Hugging Face Hub: <hf-username>/healthcare-gpt2-assistant]
  - model.safetensors, config.json, generation_config.json
  - tokenizer files + YAML-tagged README.md model card
              ▲
              │  AutoModelForCausalLM.from_pretrained() (@st.cache_resource)
[GitHub Repo: <github-username>/healthcare-ai-assistant] ──► [Streamlit Community Cloud]
  - app.py, requirements.txt, README.md, training_notebook.ipynb      (Public URL)
```

### Key Design Choices
| Component | Selected Option | Backup / Fallback | Engineering Rationale |
|---|---|---|---|
| **Base Model** | `gpt2` (124M params, ~500 MB) | `distilgpt2` (82M params, ~330 MB) | True decoder-only transformer; full fine-tuning completes in ~6–10 min on a Colab T4 GPU; runs reliably on Streamlit Community Cloud CPU RAM (~1–2.7 GB) without OOM or LoRA merge complexity. |
| **Dataset** | `lavita/ChatDoctor-HealthCareMagic-100k` (`input` → query, `output` → response) | `medalpaca/medical_meadow_wikidoc` (`input` → query, `output` → response) | Public, ungated, real-world patient–doctor Q&A pairs matching the healthcare assistant scenario. |
| **Subset & Split** | 3,000 cleaned rows → 90% Train (2,700) / 10% Validation (300), `seed=42` | 2,000 rows if time-constrained | Balances convergence quality against exam time limits while keeping results reproducible. |
| **PyTorch on Streamlit Cloud** | CPU-only PyTorch wheel (`--extra-index-url https://download.pytorch.org/whl/cpu`) | Standard `torch` | Prevents downloading ~2 GB CUDA binaries during Streamlit Cloud builds, avoiding build timeouts and memory spikes. |
| **Secrets Handling** | Colab Secrets (`userdata.get("HF_TOKEN")`) or `getpass` | Interactive `huggingface_hub.login()` | Ensures Hugging Face write tokens are never hardcoded in `.ipynb` or pushed to GitHub. |

### Shared Prompt Template (Zero Train/Serve Skew)
Training and inference **must** use the exact same prompt template:

```text
### Patient Query:
{question}

### Healthcare Assistant:
{answer}<|endoftext|>
```

- **At training time:** Full string including `{answer}` and `tokenizer.eos_token` (`<|endoftext|>`).
- **At inference time:** Pass everything up to `### Healthcare Assistant:\n`, decode only newly generated tokens (`outputs[0][input_len:]`), and trim any accidental spillover if the model starts generating another `### Patient Query:` turn.

---

## 3. Detailed Task Specifications

### Task 1A: Dataset Selection & Preparation
1. **Install & Verify Environment:** Install `transformers`, `datasets`, `accelerate`, `huggingface_hub`; verify GPU availability (`torch.cuda.is_available()`).
2. **Load Dataset:** Load `lavita/ChatDoctor-HealthCareMagic-100k` via `datasets.load_dataset()`.
3. **Inspect Dataset:**
   - Print dataset split sizes, column names, and 2–3 raw examples.
   - Check null/empty counts in `input` and `output`.
   - Compute basic character/word length stats to justify `max_length`.
4. **Clean & Subsample:**
   - Filter out rows where `input` or `output` is empty/whitespace or shorter than 15 characters.
   - Filter out extreme outliers (e.g., combined length > 2,000 chars) so important answers aren't truncated away.
   - Shuffle with `seed=42` and select 3,000 rows.
5. **Format for Causal Language Modeling:**
   - Map each row into a single `text` column using the shared prompt template ending with `tokenizer.eos_token`.
6. **Tokenize & Split:**
   - Load `AutoTokenizer.from_pretrained("gpt2")`.
   - Set `tokenizer.pad_token = tokenizer.eos_token`.
   - Split 90/10 into `train` and `validation` (`train_test_split(test_size=0.1, seed=42)`).
   - Tokenize both splits with `truncation=True`, `max_length=256`, `padding=False` (dynamic padding handled by collator), removing original text columns.
7. **CLM Collator:**
   - Use `DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)`.
   - Automatically pads batches dynamically, copies `input_ids` to `labels`, and masks pad tokens with `-100` for next-token prediction loss.

### Task 1B: Model Fine-Tuning
1. **Load & Configure Model:**
   - Load `AutoModelForCausalLM.from_pretrained("gpt2")`.
   - Align `model.config.pad_token_id = tokenizer.pad_token_id`.
2. **Baseline Check (Recommended for Exam Proof):**
   - Run 2 sample healthcare prompts through the **untrained** base `gpt2` model and print outputs for before-vs-after comparison.
3. **Training Arguments:**
   - `output_dir="./healthcare-gpt2-checkpoints"`
   - `num_train_epochs=3`
   - `learning_rate=5e-5`, `warmup_ratio=0.05`, `weight_decay=0.01`
   - `per_device_train_batch_size=8`, `per_device_eval_batch_size=8`
   - `gradient_accumulation_steps=2` (effective batch size = 16)
   - `eval_strategy="epoch"`, `save_strategy="epoch"`, `save_total_limit=2`
   - `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`
   - `fp16=torch.cuda.is_available()`, `logging_steps=50`, `report_to="none"`, `seed=42`
4. **Train & Evaluate:**
   - Run `trainer.train()` and `eval_results = trainer.evaluate()`.
   - Compute and print **Validation Perplexity** (`math.exp(eval_results["eval_loss"])`).
   - Run the same 2 sample healthcare prompts through the fine-tuned model to demonstrate improvement.
5. **Save Locally:**
   - Save model and tokenizer to `./healthcare-gpt2-assistant` via `trainer.save_model()` and `tokenizer.save_pretrained()`.

### Task 2: Publish Model to Hugging Face Hub
1. **Authenticate:** Login securely using a Hugging Face **Write** token (never hardcoded in notebook cells).
2. **Create & Push Repository:**
   - Repo ID: `<hf-username>/healthcare-gpt2-assistant` (public).
   - Push model weights, config, and tokenizer via `model.push_to_hub(repo_id)` and `tokenizer.push_to_hub(repo_id)`.
3. **Upload Model Card (`README.md`):**
   - Include YAML frontmatter (`base_model: gpt2`, `datasets: [lavita/ChatDoctor-HealthCareMagic-100k]`, `language: [en]`, `pipeline_tag: text-generation`, `tags: [healthcare, causal-lm, gpt2]`).
   - Document: Model Overview, Intended Use, Training Dataset & Preprocessing, Training Hyperparameters, Evaluation Results (eval loss & perplexity), Python Usage Snippet, and Medical Disclaimer / Limitations.
   - Upload via `HfApi().upload_file()`.
4. **Direct Hub Verification (Required):**
   - In a clean verification cell, load directly from `repo_id` (not local disk) using `AutoTokenizer.from_pretrained(repo_id)` and `AutoModelForCausalLM.from_pretrained(repo_id)`.
   - Run inference on 2–3 healthcare queries and print the generated responses.

### Task 3: GitHub Repository
Create a public repository `<github-username>/healthcare-ai-assistant` with the following structure:

```text
healthcare-ai-assistant/
├── app.py                     # Complete Streamlit application
├── requirements.txt           # CPU-friendly runtime dependencies
├── training_notebook.ipynb    # Executed Colab notebook (Tasks 1 & 2)
├── README.md                  # Purpose, architecture, links, local & cloud run guide
└── .gitignore                 # Ignores __pycache__/, .venv/, checkpoints/, .env
```

#### `README.md` Required Sections
- Project purpose and healthcare assistant scenario
- Architecture summary (model, dataset, fine-tuning pipeline)
- Links to the **Hugging Face Model Repo** and **Live Streamlit App**
- Step-by-step instructions to run locally (`git clone`, `pip install -r requirements.txt`, `streamlit run app.py`)
- Deployment notes for Streamlit Community Cloud
- Medical disclaimer

### Task 4: Public Streamlit Application Deployment
1. **Model Loading:**
   - Read `MODEL_ID` (defaulting to `<hf-username>/healthcare-gpt2-assistant`, overridable via environment variable).
   - Load tokenizer and model inside `@st.cache_resource` so weights download once and persist across user interactions.
2. **User Interface (`app.py`):**
   - Clear header, brief description, and prominent medical disclaimer banner.
   - Text area / chat input for user healthcare queries + 3–4 one-click example healthcare prompts.
   - Sidebar decoding controls:
     - `max_new_tokens` (slider: 50–250, default 150)
     - `temperature` (slider: 0.2–1.2, default 0.7)
     - `top_p` (slider: 0.5–1.0, default 0.9)
     - `repetition_penalty` (slider: 1.0–1.5, default 1.15)
3. **Inference & Post-Processing:**
   - Format prompt with the exact shared template (`### Patient Query:\n{user_prompt}\n\n### Healthcare Assistant:\n`).
   - Run `model.generate()` under `with torch.no_grad():` with `do_sample=True`, `eos_token_id=tokenizer.eos_token_id`, `pad_token_id=tokenizer.eos_token_id`.
   - Slice only newly generated tokens and truncate at `### Patient Query:` if the model attempts to start a new turn.
   - Display a spinner while generating and handle empty inputs or loading errors gracefully.
4. **Cloud Deployment:**
   - Deploy on **Streamlit Community Cloud** pointing to `<github-username>/healthcare-ai-assistant`, branch `main`, main file `app.py`.
   - Verify the public URL in an incognito browser window with at least 2 test healthcare prompts.

---

## 4. Acceptance & Pre-Submission Checklist

- [ ] **Task 1:** Notebook inspects dataset, formats for CLM, tokenizes with `pad_token = eos_token`, splits train/val, fine-tunes `gpt2`, logs `eval_loss` + perplexity, and saves locally.
- [ ] **Task 2:** Public HF repo contains weights, tokenizer, config, and YAML-tagged model card; direct Hub reload cell runs cleanly.
- [ ] **Task 3:** Public GitHub repo contains `app.py`, `requirements.txt`, `training_notebook.ipynb`, `README.md`, and `.gitignore` (with no leaked API tokens).
- [ ] **Task 4:** Public Streamlit URL loads the HF model without OOM/timeout, accepts user prompts, and displays clean healthcare responses + disclaimer.
