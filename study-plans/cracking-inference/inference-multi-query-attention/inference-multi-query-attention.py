import torch

def multi_query_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_query_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns an attention tensor with the same shape as hidden_states.
    """
    B, T, D = hidden_states.shape
    d_k = D // num_query_heads
    
    Q = hidden_states @ w_q # (B, T, Dq)
    K = hidden_states @ w_k # (B, T, Dkv)
    V = hidden_states @ w_v # (B, T, Dkv)

    Q = Q.view(B, T, num_query_heads, d_k).transpose(1, 2) # (B, H, T, d_k)
    K = K.unsqueeze(1) # (B, 1, T, Dkv)
    V = V.unsqueeze(1) # (B, 1, T, Dkv)

    scores = Q @ K.transpose(-2, -1) / d_k ** 0.5
    if causal:
        mask = torch.tril(torch.ones((T, T), dtype=torch.bool))
        scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1) # (B, H, T, T)

    outputs = weights @ V # (B, H, T, Dk)
    outputs = outputs.transpose(1, 2).reshape(B, T, -1)

    return outputs @ w_o
