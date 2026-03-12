print("Starting translation training...")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import MarianTokenizer

# -----------------------
# Device
# -----------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------
# Load Dataset
# -----------------------

print("Loading dataset...")

dataset = load_dataset(
    "opus100",
    "en-hi",
    split="train[:50000]"  # smaller subset for faster testing
)

print("Dataset loaded:", len(dataset))

# -----------------------
# Tokenizer
# -----------------------

tokenizer = MarianTokenizer.from_pretrained(
    "Helsinki-NLP/opus-mt-en-hi"
)

vocab_size = tokenizer.vocab_size
print("Tokenizer vocab size:", vocab_size)

MAX_LEN = 64


def tokenize(batch):

    en = [x["en"] for x in batch["translation"]]
    hi = [x["hi"] for x in batch["translation"]]

    src = tokenizer(
        en,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

    tgt = tokenizer(
        hi,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

    return {
        "input_ids": src["input_ids"],
        "labels": tgt["input_ids"]
    }


dataset = dataset.map(tokenize, batched=True)

dataset.set_format(
    type="torch",
    columns=["input_ids", "labels"]
)

# -----------------------
# DataLoader
# -----------------------

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

# -----------------------
# Transformer Model
# -----------------------

class TransformerModel(nn.Module):

    def __init__(self, vocab_size, d_model=256):

        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=8,
            num_encoder_layers=3,
            num_decoder_layers=3,
            batch_first=True
        )

        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):

        src = self.embedding(src)
        tgt = self.embedding(tgt)

        out = self.transformer(src, tgt)

        return self.fc(out)


model = TransformerModel(vocab_size).to(device)

# -----------------------
# Training Setup
# -----------------------

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

print("Starting training...")

EPOCHS = 10

# -----------------------
# Training Loop
# -----------------------

for epoch in range(EPOCHS):

    total_loss = 0

    for batch in loader:

        src = batch["input_ids"].to(device)
        tgt = batch["labels"].to(device)

        optimizer.zero_grad()

        # Teacher forcing shift
        output = model(src, tgt[:, :-1])

        loss = criterion(
            output.reshape(-1, output.size(-1)),
            tgt[:, 1:].reshape(-1)
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {total_loss:.4f}")

print("Training complete!")

# -----------------------
# Simple Test Translation
# -----------------------

print("\nTesting translation...")

test_sentence = "Hello how are you"

tokens = tokenizer(
    test_sentence,
    return_tensors="pt",
    padding="max_length",
    truncation=True,
    max_length=MAX_LEN
).input_ids.to(device)

with torch.no_grad():

    output = model(tokens, tokens)

pred = output.argmax(-1)

translation = tokenizer.decode(
    pred[0],
    skip_special_tokens=True
)

print("Input:", test_sentence)
print("Output:", translation)