import torch
import torch.nn as nn
from transformers import BertModel

class CNNBERT(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super(CNNBERT, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.conv1 = nn.Conv1d(in_channels=768, out_channels=128, kernel_size=3)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state   # [batch, seq_len, 768]
        x = hidden_states.permute(0, 2, 1)          # [batch, 768, seq_len]
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x).squeeze(-1)                # [batch, 128]
        x = self.dropout(x)
        logits = self.fc(x)
        return logits