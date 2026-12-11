import torch

def causal_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 tensor of shape (batch, seq_q, d_v).
    """
    D = Q.shape[-1]
    Tq = Q.shape[-2]
    Tk = K.shape[1]
    scores = Q @ K.transpose(-2, -1) / D ** 0.5
    mask = torch.tril(torch.ones((Tq, Tk), dtype=torch.bool))
    scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1)

    return weights @ V
