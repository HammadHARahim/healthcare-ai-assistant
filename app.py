"""Healthcare information assistant.

Loads a fine-tuned GPT-2 model from the Hugging Face Hub and answers general
healthcare questions. Training and inference share one prompt template.

Set the model before deploying:
  export MODEL_ID="your-username/healthcare-gpt2-assistant"
or edit DEFAULT_MODEL_ID below. A Streamlit secret named MODEL_ID overrides
the default as well.
"""

import os
import threading

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "HammadHARahim/healthcare-gpt2-assistant"
DISCLAIMER = (
    "This assistant provides general healthcare information only. It is not a "
    "substitute for professional medical advice, diagnosis, or treatment. "
    "Always talk with a qualified clinician about your own health. If this is "
    "an emergency, contact local emergency services."
)
EXAMPLES = [
    (
        "Sleep",
        "I have trouble falling asleep and I wake up during the night. What habits can make sleep more regular?",
    ),
    (
        "Food",
        "I want to eat in a more heart-healthy way. What does that pattern of eating usually include?",
    ),
    (
        "Handwashing",
        "I keep catching mild colds. How does washing hands help limit common infections?",
    ),
    (
        "Checkups",
        "I have a routine checkup coming up. What questions are useful to prepare?",
    ),
]
TURN_MARKER = "### Patient Query:"
_GENERATE_LOCK = threading.Lock()


def resolve_model_id() -> str:
    env_value = os.environ.get("MODEL_ID", "").strip()
    if env_value:
        return env_value
    try:
        secret_value = str(st.secrets["MODEL_ID"]).strip()
    except Exception:
        secret_value = ""
    return secret_value or DEFAULT_MODEL_ID


def build_prompt(question: str) -> str:
    return (
        "### Patient Query:\n"
        f"{question.strip()}\n\n"
        "### Healthcare Assistant:\n"
    )


@st.cache_resource(show_spinner="Loading the healthcare model from Hugging Face…")
def load_model(model_id: str):
    """Download the tokenizer and weights once, then reuse them across reruns."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = True
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model.to(device)
    return tokenizer, model, device


def generate_answer(
    question: str,
    tokenizer,
    model,
    device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> str:
    prompt = build_prompt(question)
    context_limit = int(getattr(model.config, "n_positions", 1024))
    max_prompt_tokens = max(32, min(256, context_limit - int(max_new_tokens)))
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
    prompt_length = int(encoded["input_ids"].shape[1])
    with _GENERATE_LOCK:
        with torch.no_grad():
            outputs = model.generate(
                **encoded,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
    text = tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True)
    if TURN_MARKER in text:
        text = text.split(TURN_MARKER, 1)[0]
    return text.strip()


st.set_page_config(
    page_title="Healthcare information assistant",
    page_icon="🩺",
    layout="centered",
)
MODEL_ID = resolve_model_id()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Healthcare information assistant")
st.write(
    "Ask a general healthcare question. Answers come from a GPT-2 model "
    "fine-tuned on public patient–clinician conversations."
)
st.warning(DISCLAIMER, title="Medical disclaimer")

with st.sidebar:
    st.header("Decoding")
    max_new_tokens = st.slider(
        "Reply length (max_new_tokens)",
        min_value=50,
        max_value=250,
        value=150,
        step=10,
        help="How many new tokens the model may write.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.2,
        max_value=1.2,
        value=0.7,
        step=0.05,
        help="Lower is more predictable. Higher varies more.",
    )
    top_p = st.slider(
        "Top p",
        min_value=0.5,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Cuts off the least likely tokens.",
    )
    repetition_penalty = st.slider(
        "Repetition penalty",
        min_value=1.0,
        max_value=1.5,
        value=1.15,
        step=0.05,
        help="Discourages repeating the same phrase.",
    )
    st.caption(f"Model: {MODEL_ID}")
    if st.button("Clear conversation"):
        st.session_state.messages = []

if "YOUR_HF_USERNAME" in MODEL_ID:
    st.error(
        "Set MODEL_ID to your public Hugging Face repo, for example "
        "username/healthcare-gpt2-assistant. You can export MODEL_ID, add it "
        "as a Streamlit secret, or edit DEFAULT_MODEL_ID in app.py."
    )
    st.stop()

try:
    tokenizer, model, device = load_model(MODEL_ID)
except Exception as exc:
    st.error(
        "The model could not be loaded. Confirm that the Hugging Face repo is "
        "public and that MODEL_ID matches it."
    )
    st.caption(str(exc))
    st.stop()

example_prompt = None
if not st.session_state.messages:
    with st.container(horizontal=True, wrap=True):
        for index, (label, question) in enumerate(EXAMPLES):
            if st.button(label, key=f"example-{index}"):
                example_prompt = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not st.session_state.messages and example_prompt is None:
    st.caption("Ask a question below, or choose an example.")

typed_prompt = st.chat_input("Ask a general healthcare question")
prompt = example_prompt if example_prompt else typed_prompt

if prompt is not None:
    question = prompt.strip()
    if not question:
        st.warning("Enter a healthcare question before asking for a response.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Generating a response…"):
                    answer = generate_answer(
                        question,
                        tokenizer,
                        model,
                        device,
                        max_new_tokens,
                        temperature,
                        top_p,
                        repetition_penalty,
                    )
            except Exception as exc:
                st.error(f"Generation failed. Try again in a moment. Details: {exc}")
            else:
                if not answer:
                    answer = (
                        "The model returned no text. Try the question again, or "
                        "raise Reply length in the sidebar."
                    )
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
