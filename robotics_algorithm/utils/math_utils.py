import numpy as np

# import math


def normalize_angle(angle):
    """Normalize an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def smooth(scalars: list[float], weight: float = 0.5) -> list[float]:  # Weight between 0 and 1
    """
    Smooth a list of scalars by applying exponential smoothing with a given weight.

    Args:
        scalars: List of scalars to be smoothed.
        weight: Weight between 0 and 1 for exponential smoothing.

    Return:
        List of smoothed values.
    """
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = list()
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)  # Save it
        last = smoothed_val  # Anchor the last smoothed value

    return smoothed


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix of a 3D vector."""
    assert v.shape == (3,), "Input vector must be 3-dimensional."
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
