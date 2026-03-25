import json


class DataLoader:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.system_prompt = ""
    
    def load(self, data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        # New format: prompt-only dataset with a shared instruction list and optional prefix/suffix.
        # positive := prefix + instruction + suffix
        # negative := instruction
        if "system_prompt" in dataset:
            self.system_prompt = dataset['system_prompt']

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
                dataset["positive"] = dataset["positive"] * len(dataset['user'])
            if "negative" in dataset and len(dataset["negative"]) == 1:
                dataset["negative"] = dataset["negative"] * len(dataset['user'])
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
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": item}
                ]
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            elif isinstance(item, dict):
                msgs = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": item["user"]}, 
                ]
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                text += item["assistant"]
            formatted.append(text)
        return formatted
    '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nGive three tips for staying healthy.<|im_end|>\n<|im_start|>assistant\nSure! Let me<|im_end|>\n'