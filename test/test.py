from dataset import DataLoader
from dotenv import load_dotenv
load_dotenv()

import os
from transformers import AutoTokenizer

model_path = os.environ['MODEL_PATH']

tokenizer = AutoTokenizer.from_pretrained(model_path)
data_path = "test/cast/data.json"
loader = DataLoader(tokenizer)
pos_texts, neg_texts = loader.load(data_path)
all_texts = pos_texts + neg_texts
print(pos_texts[0])