# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCAE(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=100, num_classes=4):
        super(GCAE, self).__init__()
        vocab_size, embed_dim = embedding_matrix.shape
        self.embed = nn.Embedding.from_pretrained(torch.tensor(embedding_matrix, dtype=torch.float))
        self.conv = nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1)
        self.gate = nn.Conv1d(embed_dim, hidden_dim, kernel_size=3, padding=1)
        self.linear = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embed(x)  # [B, L, D]
        emb = emb.permute(0, 2, 1)  # [B, D, L]
        conv_out = torch.tanh(self.conv(emb))
        gate_out = torch.sigmoid(self.gate(emb))
        gated = conv_out * gate_out
        pooled = F.avg_pool1d(gated, kernel_size=gated.shape[2]).squeeze(2)
        return self.linear(pooled)
