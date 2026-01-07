"""
Stroke representation utilities.

Each handwritten expression is represented as a sequence of points:
    (x_norm, y_norm, delta_t, pen_state)

- x_norm, y_norm ∈ [0, 1], normalized by canvas size
- delta_t ∈ [0, 1], normalized and clipped time difference
- pen_state ∈ {0, 1}, where:
    0 = pen up
    1 = pen down
"""

from typing import Dict
import numpy as np


# Maximum time gap (in seconds or normalized time units) used for clipping delta_t
MAX_DELTA_T = 1.0


def normalize_strokes(
    strokes: Dict,
    canvas_width: float,
    canvas_height: float
) -> np.ndarray:
    """
    Convert raw stroke data into a normalized point sequence.

    Args:
        strokes: Dict with key "strokes", where each stroke is a list of
                 (x, y, t, pen_state) tuples.
        canvas_width: Width of the drawing canvas.
        canvas_height: Height of the drawing canvas.

    Returns:
        points: np.ndarray of shape (T, 4)
                [x_norm, y_norm, delta_t, pen_state]
    """
    points = []

    for stroke in strokes["strokes"]:
        prev_t = None

        for i, (x, y, t, pen_state) in enumerate(stroke):
            x_norm = x / canvas_width
            y_norm = y / canvas_height

            if i == 0:
                # Explicit stroke boundary
                delta_t = 0.0
                pen_state = 0  # pen up at stroke start
            else:
                delta_t = t - prev_t
                delta_t = min(delta_t, MAX_DELTA_T) / MAX_DELTA_T

            prev_t = t
            points.append([x_norm, y_norm, delta_t, pen_state])

    return np.array(points, dtype=np.float32)


def generate_dummy_strokes(T: int = 200) -> np.ndarray:
    """
    Generate a fake stroke sequence for debugging the model pipeline.

    Args:
        T: Number of points in the sequence.

    Returns:
        points: np.ndarray of shape (T, 4)
    """
    points = []
    prev_t = 0.0

    for _ in range(T):
        x = np.random.rand()
        y = np.random.rand()
        t = np.random.rand()
        pen_state = np.random.randint(0, 2)

        delta_t = t - prev_t
        delta_t = min(delta_t, MAX_DELTA_T) / MAX_DELTA_T
        prev_t = t

        points.append([x, y, delta_t, pen_state])

    return np.array(points, dtype=np.float32)
