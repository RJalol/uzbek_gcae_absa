# utils.py
import numpy as np

def load_embeddings(path, vocab_size=20000):
    word2idx = {'<pad>': 0, '<unk>': 1}
    vectors = [np.zeros(300), np.random.randn(300)]

    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 301: continue
            word = parts[0]
            vec = np.array(list(map(float, parts[1:])))
            if word not in word2idx:
                word2idx[word] = len(word2idx)
                vectors.append(vec)
            if len(word2idx) >= vocab_size:
                break
    embeddings = np.stack(vectors)
    return word2idx, embeddings
