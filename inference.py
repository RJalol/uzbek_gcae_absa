# inference.py
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.nn.functional import softmax
from model import GCAE
from utils import load_embeddings
from dataset import UzbekABSADataset
import nltk

# POS tagger model
pos_model_name = "latofat/uzpostagger-latin-3"
pos_tokenizer = AutoTokenizer.from_pretrained(pos_model_name)
pos_model = AutoModelForTokenClassification.from_pretrained(pos_model_name)

def extract_aspect_terms(text):
    inputs = pos_tokenizer(text, return_tensors="pt")
    outputs = pos_model(**inputs).logits
    probs = softmax(outputs, dim=-1)
    preds = torch.argmax(probs, dim=-1)
    tokens = pos_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    labels = [pos_model.config.id2label[p.item()] for p in preds[0]]
    
    # Return nouns as aspect terms
    aspect_terms = []
    for token, label in zip(tokens, labels):
        if "NOUN" in label:
            aspect_terms.append(token.replace("▁", ""))
    return list(set(aspect_terms))

def predict_sentiment(model, word2idx, text, aspect_terms, max_len=80):
    tokens = text.lower().split()
    x = [word2idx.get(w, word2idx['<unk>']) for w in tokens]
    x = x[:max_len] + [word2idx['<pad>']] * (max_len - len(x))
    x = torch.tensor([x]).cuda()
    
    output = model(x)
    pred = torch.argmax(output, dim=1).item()
    label_map = {0: "Negative", 1: "Neutral", 2: "Positive", 3: "Conflict"}
    return label_map.get(pred, "Unknown")

def run_inference(text):
    word2idx, embedding_matrix = load_embeddings("embeddings/uzbek_fasttext.vec")
    model = GCAE(embedding_matrix)
    model.load_state_dict(torch.load("best_model.pt"))  # Modelni saqlagan faylingiz
    model.cuda()
    model.eval()
    
    aspect_terms = extract_aspect_terms(text)
    results = {}
    for aspect in aspect_terms:
        sentiment = predict_sentiment(model, word2idx, text, aspect_terms)
        results[aspect] = sentiment
    
    return results

if __name__ == "__main__":
    input_text = input("Matn kiriting: ")
    results = run_inference(input_text)
    print("\nNatijalar:")
    for aspect, sentiment in results.items():
        print(f"{aspect} → {sentiment}")
