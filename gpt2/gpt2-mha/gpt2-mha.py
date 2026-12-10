import torch

def multi_head_attention(x: torch.Tensor, W_q: torch.Tensor, b_q: torch.Tensor, W_k: torch.Tensor, b_k: torch.Tensor, W_v: torch.Tensor, b_v: torch.Tensor, W_o: torch.Tensor, b_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns causal multi-head attention outputs with the same shape as x.
    """
    B, S, D = x.shape
    Dh = D // num_heads
    
    Q = x @ W_q.T + b_q # (B, S, D)
    K = x @ W_k.T + b_k # (B, S, D)
    V = x @ W_v.T + b_v # (B, S, D)

    Q = Q.reshape(B, S, num_heads, -1).transpose(1, 2) # (B, Nh, S, Dh)
    K = K.reshape(B, S, num_heads, -1).transpose(1, 2) # (B, Nh, S, Dh)
    V = V.reshape(B, S, num_heads, -1).transpose(1, 2) # (B, Nh, S, Dh)

    scores = Q @ K.transpose(-2, -1) / Dh ** 0.5
    mask = torch.tril(torch.ones((S, S), dtype=torch.bool))
    scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1) # (B, Nh, S, S)

    outputs = weights @ V # (B, Nh, S, Dh)
    outputs = outputs.transpose(1, 2).reshape(B, S, -1) # (B, S, D)
    outputs = outputs @ W_o.T + b_o

    return outputs

    
