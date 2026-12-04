import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    # query (B, Hq, D)
    # kv (B, Hkv, D)
    # cache (B, Hkv, S, D)
    B, Hq, D = query.shape
    Hkv = new_key.shape[1]
    group_size = num_query_heads // Hkv

    query = query.unsqueeze(2) # (B, Hq, 1, D)
    query = query.reshape(B, Hkv, group_size, 1, D) # (B, Hkv, G, 1, D)

    new_key_cache = torch.cat([key_cache, new_key.unsqueeze(2)], dim=2) # (B, Hkv, S+1, D)
    new_value_cache = torch.cat([value_cache, new_value.unsqueeze(2)], dim=2) # (B, Hkv, S+1, D)
    key = new_key_cache.unsqueeze(2) # (B, Hkv, 1, S+1, D)
    value = new_value_cache.unsqueeze(2) # (B, Hkv, 1, S+1, D)

    scores = query @ key.transpose(-2, -1) / D ** 0.5 # (B, Hkv, G, 1, S+1)
    weights = torch.softmax(scores, dim=-1)
    outputs = weights @ value # (B, Hkv, G, 1, D)
    outputs = outputs.squeeze(3) # (B, Hkv, G, D)
    outputs = outputs.reshape(B, -1, D)

    return {"output": outputs, "new_key_cache": new_key_cache, "new_value_cache": new_value_cache}

