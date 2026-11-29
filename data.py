# vocabulary, encode/decode, train/val split, get_batch
import torch 

def build_vocabulary(text):
    """Return the sorted distinct characters and both lookup tables."""
    chars = sorted(set(text))
    text_to_id = {char: i for i, char in enumerate(chars)}
    id_to_text = {i: char for i, char in enumerate(chars)}
    return chars, text_to_id, id_to_text


def encode(string, text_to_id):
    """Turn a string into a list of token ids."""
    return [text_to_id[char] for char in string]


def decode(ids, id_to_text):
    """Turn a list of token ids back into a string."""
    return "".join(id_to_text[i] for i in ids)

def split(ids, train_fraction=0.9):
    # 1. compute the cut index n
    # 2. return the two slices
    n = len(ids) * train_fraction
    return ids[:int(n)], ids[int(n):]

def get_batch(data, T, B):
    starts = torch.randint(len(data) - T, size=(B,))
    # inputs
    x = torch.stack([data[s:s + T] for s in starts])
    
    # targets
    y = torch.stack([data[s + 1:s + T + 1] for s in starts])
    return x, y
