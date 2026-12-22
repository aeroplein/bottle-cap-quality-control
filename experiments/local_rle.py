import numpy as np

def decode_mask(segmentation):
    counts = segmentation["counts"]
    if isinstance(counts, str):
        runs, value, shift = [], 0, 0
        for char in counts:
            code = ord(char) - 48
            value |= (code & 31) << shift
            shift += 5
            if code & 32:
                continue
            if code & 16:
                value |= -1 << shift
            runs.append(value + (runs[-2] if len(runs) > 2 else 0))
            value, shift = 0, 0
    else:
        runs = counts
    height, width = segmentation["size"]
    if any(run < 0 for run in runs) or sum(runs) != height * width:
        raise ValueError("Invalid COCO RLE")
    return np.repeat(np.arange(len(runs)) % 2, runs).astype(np.uint8).reshape((height, width), order="F")
