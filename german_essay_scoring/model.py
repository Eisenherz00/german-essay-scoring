"""Runs an open source language model on the local GPU, so no text leaves the machine.

Needs torch and transformers, which `make data` adds; the model must be downloaded already.
"""

from collections.abc import Callable

MAX_NEW_TOKENS = 256

type Generate = Callable[[str], str]


def load_model(name: str) -> Generate:
    """Loads a downloaded model onto the GPU and returns a function that answers one prompt.

    Args:
        name: The model's Hugging Face id.

    Returns:
        The function; it decodes greedily, so the same prompt gives the same answer.
    """
    from transformers import (  # type: ignore[import-not-found]  # only on the server
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", local_files_only=True).to("cuda")

    def generate(prompt: str) -> str:
        """Returns the model's answer to one prompt."""
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(chat, return_tensors="pt").to("cuda")
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return str(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    return generate
