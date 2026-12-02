import torch

@torch.no_grad()          
def generate(model, idx, max_new_tokens):
    # idx has shape (B, T): the starting context
    for _ in range(max_new_tokens):
        context = idx[:, -model.block_size:]            # keep only the last positions
        logits, _ = model(context) # (Bigram Model: forward takes idx, targets)
        last = logits[:, -1, :]                  # keep the last position
        probs = torch.softmax(last, dim=-1) 
        next_id = torch.multinomial(probs, num_samples=1)               # shape (B, 1)
        idx = torch.cat([idx, next_id], dim=1)                   # append it to the context
        
    return idx