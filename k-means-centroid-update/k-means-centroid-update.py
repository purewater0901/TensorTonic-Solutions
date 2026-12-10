import numpy as np

def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    """
    Returns one updated centroid for each cluster.
    """
    # Write code here
    points = np.array(points, dtype=np.float32)
    assignments = np.array(assignments, dtype=np.int32)
    B, D = points.shape
    centroids = np.zeros((k, D))
    
    for i in range(k):
        mask = assignments == i
        target_points = points[mask]
        centroids[i] = np.mean(target_points, axis=0)

    return centroids

        
        