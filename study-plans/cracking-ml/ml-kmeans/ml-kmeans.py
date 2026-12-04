import numpy as np

def kmeans(X: list, k: int, max_iters: int = 100, seed: int = 42) -> tuple:
    """
    Returns cluster labels and the final centroid matrix.
    """
    def find_min_ids(query_points, centroids):
        diff = query_points[:, None, :] - centroids[None, :, :]
        dist = np.linalg.norm(diff, axis=-1) # (B, K)
        min_ids = np.argmin(dist, axis=-1) # (B, )
        return min_ids
        
    rng = np.random.RandomState(seed)
    
    X = np.array(X, dtype=float)
    B, D = X.shape 

    init_ids = rng.choice(B, size=k, replace=False)
    centroids = X[init_ids]

    for i in range(max_iters):
        old_centroids = centroids.copy()
        min_ids = find_min_ids(X, centroids)
        
        for j in range(k):
            mask = min_ids == j # (B, )
            target_points = X[mask] # (B, D)
            if len(target_points) == 0:
                continue
            centroids[j] = np.mean(target_points, axis=0)

        diff = centroids - old_centroids
        dist = np.linalg.norm(diff, axis=-1)
        if np.max(dist) < 1e-6:
            break

    min_ids = find_min_ids(X, centroids)

    return min_ids, centroids
        
