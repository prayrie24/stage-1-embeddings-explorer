"""
STAGE 1 — EXERCISE 3b: RUN AN OPEN MODEL VIA HUGGING FACE TRANSFORMERS
========================================================================
This runs a small language model (GPT-2) directly from Hugging Face.
No Ollama needed. The model downloads once and is cached on your machine.

GPT-2 (124M params, 548MB) is tiny by today's standards but shows
ALL the same mechanics as modern LLMs — just less capable.

Hugging Face = the "GitHub for AI models". Thousands of open-source
models are hosted there, all downloadable with one line of code.
"""

from transformers import pipeline, AutoTokenizer
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("HUGGING FACE: RUNNING A LOCAL OPEN MODEL")
print("=" * 60)
print()
print("Loading GPT-2 from Hugging Face Hub (downloads ~548MB on first run)...")
print("After first download it runs from cache - no internet needed.")
print()

# --- STEP 1: Load the tokenizer ---
# The tokenizer converts text <-> token IDs for this specific model
# Every model has its OWN tokenizer with its own vocabulary
tokenizer = AutoTokenizer.from_pretrained("gpt2")

print("Tokenizer loaded. Let's see how GPT-2 tokenizes text:\n")

# Show GPT-2's own tokenization (slightly different from cl100k_base we used in script 1)
samples = [
    "Hello, world!",
    "artificial intelligence",
    "I love learning about AI engineering",
]
for text in samples:
    ids = tokenizer.encode(text)
    # Decode each token ID back to readable text (avoids BPE special chars)
    words = [tokenizer.decode([i]) for i in ids]
    print(f"  Text  : {repr(text)}")
    print(f"  Tokens: {words}")
    print(f"  IDs   : {ids}")
    print()

# --- STEP 2: Load the model for text generation ---
# "text-generation" pipeline = give it some text, it predicts what comes next
# This is exactly what ChatGPT does — predict the next token, then the next, then the next
print("Loading GPT-2 model for text generation...")
from transformers import AutoModelForCausalLM
import torch

model_lm = AutoModelForCausalLM.from_pretrained("gpt2")
model_lm.eval()
print("Model loaded!\n")


def generate(prompt: str, max_new_tokens: int = 30, temperature: float = 0.8) -> str:
    """Encode prompt, run the model, decode the new tokens."""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model_lm.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = output[0][input_ids.shape[-1]:]   # only the generated part
    return tokenizer.decode(new_ids, skip_special_tokens=True)


print("=" * 60)
print("TEXT GENERATION: NEXT TOKEN PREDICTION")
print("=" * 60)
print()
print("GPT-2 works by predicting: 'given everything so far, what token comes next?'")
print("It does this one token at a time until it hits max_new_tokens.\n")

prompts = [
    "Artificial intelligence is",
    "The best way to learn programming is",
    "Python is a popular language because",
]

for prompt in prompts:
    new_part = generate(prompt, max_new_tokens=30, temperature=0.8)
    print(f"  Prompt   : {repr(prompt)}")
    print(f"  Generated: {repr(new_part.strip())}")
    print()

print("=" * 60)
print("TEMPERATURE: how it changes randomness")
print("=" * 60)
print()
print("Same prompt, different temperature settings:\n")

prompt = "Machine learning is"
for temp in [0.1, 0.7, 1.5]:
    new_part = generate(prompt, max_new_tokens=20, temperature=temp)
    print(f"  temperature={temp}: {repr(new_part.strip())}")
print()
print("Low temp (0.1) = boring but safe")
print("Mid temp (0.7) = balanced (most APIs default here)")
print("High temp (1.5) = creative / chaotic")

print()
print("=" * 60)
print("KEY CONCEPTS DEMONSTRATED")
print("=" * 60)
print("""
1. TOKENIZER: Every model has its own tokenizer. GPT-2 uses 'BPE'
   (Byte Pair Encoding) - same family as GPT-4's tokenizer.

2. PARAMETERS vs CONTEXT:
   - GPT-2 has 124 MILLION parameters (weights learned during training)
   - Modern models: GPT-4 ~1.8 TRILLION, Llama 3 70B, Qwen 2.5 72B
   - Parameters = knowledge baked in. Context = what you give it NOW.

3. AUTOREGRESSIVE GENERATION:
   "The" -> predicts "cat" -> "The cat" -> predicts "sat" -> repeat...
   Every ChatGPT response is just this loop running thousands of times.

4. TEMPERATURE = sampling randomness:
   The model outputs PROBABILITIES for every possible next token.
   Temperature scales those probabilities before sampling.
   Low temp -> always pick the most likely token (boring but safe)
   High temp -> sometimes pick unlikely tokens (creative but weird)

5. THIS IS THE SAME THING OPENAI/ANTHROPIC DO - just at massive scale.
   GPT-2 (124M params) -> GPT-4 (~1.8T params): same mechanism, 10,000x bigger.
""")
