"""Optional CPU reference for E5 parity. Requires locally installed torch and transformers."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=["query", "passage"], default="query")
    args = parser.parse_args()

    texts = args.input_file.read_text(encoding="utf-8").splitlines()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True
    ).cpu().eval()
    inputs = tokenizer(
        [f"{args.role}: {text}" for text in texts],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings = F.normalize(pooled, p=2, dim=1)
    with args.output.open("w", encoding="utf-8", newline="\n") as writer:
        for text, ids, attention, embedding in zip(
            texts,
            inputs["input_ids"].tolist(),
            inputs["attention_mask"].tolist(),
            embeddings.tolist(),
            strict=True,
        ):
            writer.write(json.dumps({
                "text": text,
                "token_ids": ids,
                "attention_mask": attention,
                "embedding": embedding,
            }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
