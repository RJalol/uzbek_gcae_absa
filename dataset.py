# dataset.py
from datasets import load_dataset
from torch.utils.data import Dataset

class UzbekABSADataset(Dataset):
    def __init__(self, split='train', tokenizer=None, word2idx=None, max_len=80):
        data = load_dataset("Sanatbek/aspect-based-sentiment-analysis-uzbek")[split]
        self.data = data
        self.tokenizer = tokenizer
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        tokens = row['text'].split()
        aspect_tokens = row['term'].split()

        x = [self.word2idx.get(w.lower(), self.word2idx['<unk>']) for w in tokens]
        aspect_x = [self.word2idx.get(w.lower(), self.word2idx['<unk>']) for w in aspect_tokens]
        x = x[:self.max_len] + [self.word2idx['<pad>']] * (self.max_len - len(x))

        polarity = row['polarity']
        return {
            'x': x,
            'aspect': aspect_x,
            'label': polarity
        }
