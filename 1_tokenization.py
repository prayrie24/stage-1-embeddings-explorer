"""
STAGE 1 — EXERCISE 1: TOKENIZATION
====================================
This script shows how LLMs "see" text.
LLMs don't read words — they read numbers called tokens.
"""

import tiktoken

# tiktoken is OpenAI's tokenizer — the same one used by GPT-4.
# We load the "cl100k_base" encoding, which is used by GPT-4 and GPT-3.5.
# "encoding" = the rulebook that maps text chunks → numbers
enc = tiktoken.get_encoding("cl100k_base")


def show_tokens(text: str):
    """Shows how a piece of text breaks into tokens."""
    token_ids = enc.encode(text)  # text → list of numbers
    token_words = [enc.decode([t]) for t in token_ids]  # each number → what it represents

    print(f"\nINPUT TEXT : {repr(text)}")
    print(f"TOKEN IDs  : {token_ids}")
    print(f"TOKEN WORDS: {token_words}")
    print(f"TOKEN COUNT: {len(token_ids)} tokens")


print("=" * 60)
print("HOW LLMs READ TEXT: TOKENIZATION DEMO")
print("=" * 60)

# --- Example 1: a simple sentence ---
show_tokens("Hello, world!")

# --- Example 2: a longer sentence ---
show_tokens("The quick brown fox jumps over the lazy dog.")

# --- Example 3: subword tokenization ---
# Watch how "unhappiness" breaks into meaningful chunks
show_tokens("unhappiness")
show_tokens("unbelievable")

# --- Example 4: numbers are expensive! ---
# Each digit is often its own token
show_tokens("The year is 2026.")
show_tokens("12345678")

# --- Example 5: spaces matter ---
# " world" (with space) vs "world" (no space) are DIFFERENT tokens
show_tokens(" world")
show_tokens("world")

# --- Example 6: cost estimation ---
print("\n" + "=" * 60)
print("COST ESTIMATION (why token count matters)")
print("=" * 60)

paragraph = """
Artificial intelligence is transforming every industry.
From healthcare to finance, companies are using LLMs to
automate tasks, generate content, and make predictions.
"""
token_ids = enc.encode(paragraph)
token_count = len(token_ids)

# Claude Sonnet costs roughly $0.003 per 1000 input tokens
cost_per_1000 = 0.003
estimated_cost = (token_count / 1000) * cost_per_1000

print(f"\nParagraph token count : {token_count}")
print(f"Estimated API cost    : ${estimated_cost:.6f} per request")
print(f"Cost for 1000 requests: ${estimated_cost * 1000:.4f}")
print("\nKey insight: a 1M-token context window (like Claude Opus 4.8)")
print("can hold roughly 750,000 words — about 10 full novels!")
