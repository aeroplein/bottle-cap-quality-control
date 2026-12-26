"""Retrain the grayscale ResNet18 head with the ramp frames checked by Pelin.

Training: the pilot's train + validation photos and every checked ramp frame.
The 60 pilot holdout photos stay out. The stain limit is taken unchanged from gri_resnet18.py.
Run from the project folder: .venv_gpu/Scripts/python.exe experiments/rampa_resnet18.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskeli_resnet18 import station_crop
from rampa_veri_tanilama import CROP, CROPS, read_rows
from station_model import FILL, GRAY_PACK, MODELS, PROJECT, RAMP_PACK, Pilot, gray_cap

LABELS = Path(__file__).with_name('rampa_etiketleri_20261225.json')


def main():
    pilot = Pilot(MODELS[0])
    photos = [r for r in read_rows(CROP / 'split.csv') if r['split'] in ('train', 'validation')]
    frames = [f for f in json.loads(LABELS.read_text(encoding='utf-8'))['frames'] if f['label'] != 'skip']
    crops = [Image.open(CROPS / r['image_path']).convert('RGB') for r in photos]
    crops += [station_crop(Image.open(PROJECT / f"outputs/station/{f['pass_id']}.png").convert('RGB'))
              for f in frames]
    y = np.array([int(r['label']) for r in photos] + [int(f['label'] == 'bad') for f in frames])
    # Many frames show the same cap: one colour and label together counts as at most 10 photos.
    kinds = Counter((f['group'], f['label']) for f in frames)
    weight = np.array([1.] * len(photos) + [min(1, 10 / kinds[f['group'], f['label']]) for f in frames])

    x = []
    with torch.inference_mode():
        for start in range(0, len(crops), 16):
            batch = [pilot.tr(ImageOps.pad(gray_cap(c), (224, 224), Image.Resampling.BILINEAR, color=FILL))
                     for c in crops[start:start + 16]]
            x.append(pilot.net(torch.stack(batch).to(pilot.device)).cpu().numpy())
    x = np.concatenate(x)
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1, class_weight='balanced', max_iter=3000)
    lr.fit(scaler.transform(x), y, sample_weight=weight)
    RAMP_PACK.parent.mkdir(parents=True, exist_ok=False)
    with np.load(GRAY_PACK) as gray:
        np.savez(RAMP_PACK, mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_[0],
                 bias=lr.intercept_[0], stain_threshold=gray['stain_threshold'])
    print(f'{len(photos)} photos + {len(frames)} ramp frames, {int(y.sum())} defective -> {RAMP_PACK}')


if __name__ == '__main__':
    main()
