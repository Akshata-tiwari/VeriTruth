import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
from model import CNNBERT

# Example dataset class (adapt for LIAR dataset)
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(text, truncation=True, padding="max_length",
                                  max_length=self.max_len, return_tensors="pt")
        return (encoding["input_ids"].squeeze(0),
                encoding["attention_mask"].squeeze(0),
                torch.tensor(label))

# Setup
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = CNNBERT(num_classes=3)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=2e-5)

# Example: replace with your dataset loading
texts = ["Example statement 1", "Example statement 2"]
labels = [0, 1]  # 0=True, 1=Fake, 2=Rumor
dataset = TextDataset(texts, labels, tokenizer)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# Training loop
for epoch in range(3):
    for input_ids, attention_mask, labels in loader:
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} complete")

# Save model
torch.save(model.state_dict(), "saved_model/cnn_bert.pt")