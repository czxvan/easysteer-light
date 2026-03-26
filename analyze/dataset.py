from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PromptDataset:
    name: str
    prompts: list[str]
    labels: list[int] | None = None
    label_names: dict[int, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_labels(self) -> bool:
        return self.labels is not None


class DataLoader:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def load(self, data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        # New format: prompt-only dataset with a shared instruction list and optional prefix/suffix.
        # positive := prefix + instruction + suffix
        # negative := instruction
        if "instruction" in dataset:
            instructions = dataset["instruction"]
            if not isinstance(instructions, list):
                raise ValueError("dataset['instruction'] must be a list of strings")

            prefix = dataset.get("prefix", "") or ""
            suffix = dataset.get("suffix", "") or ""

            pos_prompts = [f"{prefix}{instr}{suffix}" for instr in instructions]
            neg_prompts = list(instructions)

            return self.format_data_with_template(pos_prompts), self.format_data_with_template(neg_prompts)

        if "user" in dataset:
            if "positive" in dataset and len(dataset["positive"]) == 1:
                dataset["positive"] = dataset["positive"] * len(dataset["user"])
            if "negative" in dataset and len(dataset["negative"]) == 1:
                dataset["negative"] = dataset["negative"] * len(dataset["user"])
            pos_combined = [{"user": u, "assistant": a} for u, a in zip(dataset["user"], dataset["positive"])]
            neg_combined = [{"user": u, "assistant": a} for u, a in zip(dataset["user"], dataset["negative"])]
            pos_texts = self.format_data_with_template(pos_combined)
            neg_texts = self.format_data_with_template(neg_combined)
        else:
            pos_texts = self.format_data_with_template(dataset["positive"])
            neg_texts = self.format_data_with_template(dataset["negative"])

        return pos_texts, neg_texts

    def format_data_with_template(self, data_list):
        """Format diverse data items into conversational templates via the tokenizer."""
        formatted = []
        for item in data_list:
            if isinstance(item, str):
                msgs = [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": item}
                ]
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            elif isinstance(item, dict):
                msgs = [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": item["user"]}
                ]
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                text += item["assistant"]
            else:
                raise ValueError(f"Unsupported dataset item: {item}")
            formatted.append(text)
        return formatted

    def build_prompt_texts(self, prompts: list[str]) -> list[str]:
        return self.format_data_with_template(prompts)


class PromptDatasetLoader:
    def __init__(self, tokenizer):
        self.data_loader = DataLoader(tokenizer)

    def load_binary_dataset(self, data_path: str | Path, name: str | None = None) -> PromptDataset:
        path = Path(data_path)
        positive_prompts, negative_prompts = self.data_loader.load(str(path))
        prompts = positive_prompts + negative_prompts
        labels = [1] * len(positive_prompts) + [0] * len(negative_prompts)
        return PromptDataset(
            name=name or path.stem,
            prompts=prompts,
            labels=labels,
            label_names={1: "positive", 0: "negative"},
            metadata={"source_path": str(path), "n_positive": len(positive_prompts), "n_negative": len(negative_prompts)},
        )

    def build_prompt_dataset(self, prompts: str | list[str], name: str = "adhoc_prompts") -> PromptDataset:
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        return PromptDataset(
            name=name,
            prompts=self.data_loader.build_prompt_texts(prompt_list),
            labels=None,
            metadata={"n_prompts": len(prompt_list)},
        )
