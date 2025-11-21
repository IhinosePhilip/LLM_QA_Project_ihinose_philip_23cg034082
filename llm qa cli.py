#!/usr/bin/env python3
"""
LLM_QA_CLI.py
Python CLI for Question-and-Answering using a non-ChatGPT LLM (Hugging Face Inference API by default).

Usage:
  python LLM_QA_CLI.py --question "What is recursion?"
  OR
  python LLM_QA_CLI.py   (then type a question when prompted)
"""

import argparse
import os
import re
import sys
import json
import requests

HUGGINGFACE_API = "https://api-inference.huggingface.co/models/"
api_key = os.getenv("HUGGINGFACE_API_KEY")
print(api_key)


def preprocess(text: str) -> str:
    """Basic preprocessing: lowercasing, punctuation removal (except question marks), simple tokenization."""
    text = text.strip().lower()
    # remove punctuation except keep basic question mark and parentheses for clarity
    text = re.sub(r"[^\w\s\?()]", "", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text


def build_prompt(processed_question: str) -> str:
    """Construct a simple prompt for the LLM."""
    prompt = (
        "You are a helpful assistant. Answer the user's question concisely and clearly.\n\n"
        f"QUESTION: {processed_question}\n\n"
        "Provide a short, direct answer. If additional context would help, include a brief example.\n"
    )
    return prompt


def call_huggingface(model: str, api_key: str, prompt: str, timeout=30):
    url = HUGGINGFACE_API + model
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"inputs": prompt}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        r.raise_for_status()
        resp = r.json()
        # Many HF text-generation models return an array with "generated_text"
        if isinstance(resp, list):
            # try common shapes
            if resp and isinstance(resp[0], dict) and "generated_text" in resp[0]:
                return resp[0]["generated_text"]
        if isinstance(resp, dict) and "generated_text" in resp:
            return resp["generated_text"]
        # fallback: return stringified output
        return json.dumps(resp, indent=2)
    except Exception as e:
        raise RuntimeError(f"Hugging Face call failed: {e}")


def dummy_response(question: str) -> str:
    return (
        "(Dummy response) This system is configured to forward your question to a non-ChatGPT LLM in a deployed setup.\n"
        "Example brief reply: 'That's an interesting question — here's a short explanation...'"
    )


def main():
    parser = argparse.ArgumentParser(
        description="LLM_QA_CLI - Ask a question to a non-ChatGPT LLM."
    )
    parser.add_argument(
        "--question", "-q", type=str, help="Your natural language question."
    )
    parser.add_argument(
        "--model", "-m", default="gpt2", help="Hugging Face model id (default: gpt2)."
    )
    args = parser.parse_args()

    if args.question:
        question = args.question
    else:
        question = input("Enter your question: ").strip()
        if not question:
            print("No question entered. Exiting.")
            sys.exit(0)

    print("\n[1] Preprocessing question...")
    processed = preprocess(question)
    print("Processed question:", processed)

    prompt = build_prompt(processed)

    hf_key = os.getenv("HUGGINGFACE_API_KEY", "").strip()

    print("\n[2] Sending to LLM...")
    try:
        if hf_key:
            answer = call_huggingface(args.model, hf_key, prompt)
        else:
            answer = dummy_response(question)
        print("\n[3] Answer:\n")
        print(answer)
    except Exception as e:
        print("Error while getting answer:", e)
        print("Falling back to dummy response.\n")
        print(dummy_response(question))


if __name__ == "__main__":
    main()
