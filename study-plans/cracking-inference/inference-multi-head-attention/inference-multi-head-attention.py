import torch

def multi_head_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as hidden_states.
    """
    Q = hidden_states @ w_q # (B, T, D)
    K = hidden_states @ w_k
    V = hidden_states @ w_v

    B, T, D = Q.shape
    head_dim = D // num_heads

    Q = Q.reshape(B, T, num_heads, head_dim).transpose(1, 2) # (B, H, T, Hd)
    K = K.reshape(B, T, num_heads, head_dim).transpose(1, 2) # (B, H, T, Hd)
    V = V.reshape(B, T, num_heads, head_dim).transpose(1, 2) # (B, H, T, Hd)

    scores = Q @ K.transpose(-2, -1) / head_dim ** 0.5
    if causal:
        mask = torch.tril(torch.ones((T, T), dtype=torch.bool))
        scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1)

    outputs = weights @ V # (B, H, T, Hd)
    outputs = outputs.transpose(1, 2).reshape(B, T, -1)

    return outputs @ w_o
