import numpy as np

def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    # points (B, D)
    # centroids (C, D)
    points = np.array(points)
    centroids = np.array(centroids)

    diff = points[:, None, :] - centroids[None, :, :] # (B, C, D)
    dist = np.linalg.norm(diff, axis=-1) # (B, D) 
    min_idx = np.argmin(dist, axis=-1) # (B, )

    return min_idx
    