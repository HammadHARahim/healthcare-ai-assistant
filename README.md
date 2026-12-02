# Healthcare Information AI Assistant

A decoder-only assistant that answers general healthcare questions. It is a fine-tuned `gpt2` model (124M parameters) trained on a public set of patient–clinician conversations, then served from the Hugging Face Hub by a Streamlit app.

This assistant provides **general healthcare information only**. It is not a substitute for professional medical advice, diagnosis, or treatment.

## Architecture

```text
lavita/ChatDoctor-HealthCareMagic-100k
        │  clean, keep the original 300 validation rows, train on 10,000
        ▼
Google Colab T4  ·  training_notebook.ipynb
        │  shared prompt template, GPT-2 tokenizer, stopped after epoch 4 of 10
        ▼
Hugging Face Hub  ·  HammadHARahim/healthcare-gpt2-assistant
        │  AutoModelForCausalLM.from_pretrained
        ▼
Streamlit Community Cloud  ·  app.py
```

Training and the app both use this prompt. The training text also includes the answer and the GPT-2 end-of-text token.

```text
### Patient Query:
{question}

### Healthcare Assistant:
{answer}
```

| Piece | Choice |
|---|---|
| Base model | `gpt2` |
| Dataset | `lavita/ChatDoctor-HealthCareMagic-100k` (`input` is the question, `output` is the reply) |
| Subset | 10,000 train rows and the original 300 validation rows, `seed=42` |
| Objective | Causal language modeling, `max_length=512`, `pad_token=eos_token` |
| Training | Planned 10 epochs on a T4. Published weights are epoch 4 (`checkpoint-2500`), learning rate `5e-5`, batch size 2, gradient accumulation 8, fp16 |

## Published model

The Hugging Face repository currently serves epoch 4 of the 10-epoch run. Epoch 5 had started, but it was not saved. The checkpoint was chosen because it had the lowest validation loss. The validation set is the same 300 rows as the first 3-epoch model. Lower is better.

| Epoch | Training loss | Validation loss | Perplexity |
|---|---:|---:|---:|
| 1 | 3.2365 | 3.1309 | 22.89 |
| 2 | 3.0298 | 3.0093 | 20.27 |
| 3 | 2.9138 | 2.9534 | 19.17 |
| 4 | 2.8302 | 2.9198 | 18.54 |

| Checkpoint | Validation loss | Perplexity |
|---|---:|---:|
| First 3-epoch model | 3.2368 | 25.45 |
| Published model (epoch 4) | 2.9198 | 18.54 |

## Links

- Hugging Face model: https://huggingface.co/HammadHARahim/healthcare-gpt2-assistant
- Live Streamlit app: https://healthcare-ai-assistant-jnmcpbyrte3pzxz9rr7k3l.streamlit.app/

## Train on Google Colab

Training is meant to run on a Colab T4 GPU, not on a laptop.

1. Upload `training_notebook.ipynb` to Colab, or open it from this GitHub repo with Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. In the Colab secrets panel, add a Hugging Face **write** token named `HF_TOKEN` and allow notebook access. The notebook can also ask for the token with a hidden prompt. Do not paste the token into a cell.
4. Run the notebook from top to bottom. It inspects the dataset, fine-tunes `gpt2`, prints validation loss and perplexity, pushes the model, writes the model card, and reloads the model from the Hub.
5. Download the executed notebook (**File → Download → Download .ipynb**) and commit that file, with outputs visible, back to this repository.

## Run the app locally

The app loads the Hub model. It does not train.

```bash
git clone https://github.com/HammadHARahim/healthcare-ai-assistant.git
cd healthcare-ai-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export MODEL_ID="HammadHARahim/healthcare-gpt2-assistant"
streamlit run app.py
```

`requirements.txt` installs the CPU build of PyTorch so a local or cloud install does not download CUDA libraries. You can also set `MODEL_ID` by editing `DEFAULT_MODEL_ID` in `app.py`.

## Deploy on Streamlit Community Cloud

The app is already deployed at https://healthcare-ai-assistant-jnmcpbyrte3pzxz9rr7k3l.streamlit.app/. Pushes to `main` update that same app.

1. Push this repository to GitHub on the `main` branch. The required files are `app.py`, `requirements.txt`, `training_notebook.ipynb`, `README.md`, and `.gitignore`.
2. The Community Cloud app points at this repo, branch `main`, main file `app.py`. Do not create a second app for later updates.
3. The default Python version on Community Cloud is 3.12. Leave that selected unless you have a reason to change it.
4. In **Advanced settings → Secrets**, you can set the model id:

   ```toml
   MODEL_ID = "HammadHARahim/healthcare-gpt2-assistant"
   ```

   If `DEFAULT_MODEL_ID` in `app.py` already points at your public model, the secret is optional.
5. Deploy. The first start downloads the GPT-2 weights (about 500 MB) and can take a minute. Later visits reuse the cached model.
6. Open the public URL in a private browser window and try at least two healthcare questions. Confirm the medical disclaimer is visible and the replies are only the new assistant text.

CPU inference is slower than the Colab GPU. A reply of 150 tokens can take a little while. The sidebar sliders control `max_new_tokens`, `temperature`, `top_p`, and `repetition_penalty`.

## Medical disclaimer

This assistant provides general healthcare information only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always talk with a qualified clinician about your own health. If this is an emergency, contact local emergency services.

The model has 124M parameters and was fine-tuned on 10,000 English conversations. It can be incomplete or wrong. Do not use it to decide on diagnosis, medicines, or emergency care.
