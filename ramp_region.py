"""Locate the cap in the ramp camera view."""
import cv2
import numpy as np


def rounded_region(image):
    """Match a broad rim, allowing gaps, tilt and noncircular perspective."""
    gray = cv2.resize(np.asarray(image.convert('L')), (160, 120), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    strength = np.hypot(gx, gy)
    # Bound the influence of high contrast straight rails.
    weight = np.minimum(strength / 32, 1)
    direction = np.arctan2(gy, gx)
    fields = [weight*np.cos(2*direction), weight*np.sin(2*direction)]
    y, x = np.mgrid[-58:59, -58:59]
    best = (0, None)
    for rx, ry in [(r, round(r*ratio)) for r in (26, 30, 34, 38, 42, 46)
                   for ratio in (1, 1.2, 1.36, .82) if r*ratio <= 55]:
        distance = np.hypot(x/rx, y/ry)
        rim = np.exp(-((distance-1)*min(rx,ry)/3)**2)
        rim /= rim.sum()
        angle = np.arctan2(y/ry**2, x/rx**2)
        score = sum(cv2.filter2D(field, -1, rim*normal, borderType=cv2.BORDER_CONSTANT)
                    for field, normal in zip(fields, [np.cos(2*angle), np.sin(2*angle)]))
        _, value, _, (cx,cy) = cv2.minMaxLoc(score)
        if value > best[0]:
            best = value, (cx,cy,rx,ry)
    value, ellipse = best
    if value < .35:
        return None
    cx, cy, rx, ry = ellipse
    sx, sy = image.width/160, image.height/120
    # Keep the same margin used for the pilot's training crops.
    box = (max(0, int((cx-1.13*rx)*sx)), max(0, int((cy-1.13*ry)*sy)),
           min(image.width, int(np.ceil((cx+1.13*rx)*sx))),
           min(image.height, int(np.ceil((cy+1.13*ry)*sy))))
    clipped = cx-rx < 0 or cy-ry < 0 or cx+rx >= 160 or cy+ry >= 120
    return box, value, clipped
