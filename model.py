import torch
import torch.nn as nn 
import torch.nn.functional as F

class BigramModel(nn.Module): 
  def __init__(self, vocab_size) -> None:
    super().__init__()
    self.table = nn.Embedding(vocab_size, vocab_size)

  def forward(self, idx, targets=None):   
    logits = self.table(idx)
    if targets is None: 
      return logits, None      
    B, T, V = logits.shape
    loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
    return logits, loss