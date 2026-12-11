import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns non-causal attention outputs.
    """
    D = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / D ** 0.5 
    weights = torch.softmax(scores, dim=-1)
    outputs = weights @ V

    return outputs