# train.py
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from model import GCAE
from dataset import UzbekABSADataset
from utils import load_embeddings

def train():
    word2idx, embeddings = load_embeddings("embeddings/uzbek_fasttext.vec")
    train_data = UzbekABSADataset(split='train', word2idx=word2idx)
    val_data = UzbekABSADataset(split='test', word2idx=word2idx)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32)

    model = GCAE(embeddings)
    model.cuda()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        model.train()
        total_loss = 0
        for batch in train_loader:
            x = torch.tensor(batch['x']).cuda()
            y = torch.tensor(batch['label']).cuda()

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

        evaluate(model, val_loader)

def evaluate(model, val_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            x = torch.tensor(batch['x']).cuda()
            y = torch.tensor(batch['label']).cuda()
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"Validation Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train()
