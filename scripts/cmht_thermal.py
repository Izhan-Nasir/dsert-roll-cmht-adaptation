"""Represent grayscale thermal intensity in the checkpoint's three input channels."""
import numpy as np


def prepare_thermal(item):
    images = item["images"]["camera_1"]
    for i, frame in enumerate(images):
        if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[-1] == 1):
            images[i] = np.repeat(frame.reshape(frame.shape[:2] + (1,)), 3, axis=2)
        elif frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError("Unexpected thermal image shape {}".format(frame.shape))
    return item
