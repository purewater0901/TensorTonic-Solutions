import torch

def layernorm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns layer-normalized values with the same shape as x.
    """
    x_mean = torch.mean(x, dim=-1, keepdim=True)
    x_var = (x - x_mean).square().mean(dim=-1, keepdim=True)

    x_norm = (x - x_mean) / torch.sqrt(x_var + eps)
    return gamma * x_norm + beta
    