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

class Head(nn.Module):
  def __init__(self, embed_size, head_size, block_size):
      super().__init__()
      self.query = nn.Linear(embed_size, head_size, bias=False)
      self.key = nn.Linear(embed_size, head_size, bias=False)
      self.value = nn.Linear(embed_size, head_size , bias=False)
      self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

  def forward(self, x):
      B, T, C = x.shape                  # C = embed_size
      q, k, v = self.query(x), self.key(x), self.value(x)

      scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
      scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
      weights = F.softmax(scores, dim=-1)
      return weights @ v

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, num_layers, block_size):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        self.position_embedding = nn.Embedding(block_size, embed_size)
        self.blocks = nn.Sequential(
            *[Block(embed_size, num_heads, block_size) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_size)
        self.output = nn.Linear(embed_size, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.blocks(x)
        x = self.final_norm(x)                      # final norm
        logits = self.output(x)                 # output layer
        # same loss code as before
        if targets is None: 
          return logits, None      
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
        
class MultiHead(nn.Module):
    def __init__(self, num_heads, embed_size, head_size, block_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(embed_size, head_size, block_size) for _ in range(num_heads)]
        )
        self.projection = nn.Linear(num_heads * head_size, embed_size)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.projection(out)

class FeedForward(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.ReLU(),
            nn.Linear(4 * embed_size, embed_size),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, embed_size, num_heads, block_size):
        super().__init__()
        head_size = embed_size // num_heads
        self.norm1 = nn.LayerNorm(embed_size)
        self.attention = MultiHead(num_heads, embed_size, head_size, block_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = FeedForward(embed_size)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x