"""Train the grayscale, background-free ResNet18 head and set the stain limit.

Trains on the pilot's train + validation photos; the 60 holdout photos are only scored.
Run from the project folder: .venv_gpu/Scripts/python.exe experiments/gri_resnet18.py
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rampa_kapak_kirp import crop_box
from rampa_veri_tanilama import CROP, CROPS, read_rows
from ramp_region import rounded_region
from station_model import FILL, GRAY_PACK, MODELS, PROJECT, Pilot, PixelTypes, gray_cap

LABELS = Path(__file__).with_name('gri_resnet18_etiketler.json')
PHOTOS = PROJECT / 'outputs/kapak_veri'
STATION = PROJECT / 'outputs/station'


def counts(truth, bad):
    truth, bad = np.asarray(truth), np.asarray(bad)
    return {'caught': f'{int((bad & (truth == 1)).sum())}/{int((truth == 1).sum())}',
            'false_alarms': f'{int((bad & (truth == 0)).sum())}/{int((truth == 0).sum())}'}


def main():
    pilot = Pilot(MODELS[0])

    def embed(crops):
        out = []
        with torch.inference_mode():
            for start in range(0, len(crops), 16):
                batch = [pilot.tr(ImageOps.pad(gray_cap(c), (224, 224), Image.Resampling.BILINEAR, color=FILL))
                         for c in crops[start:start + 16]]
                out.append(pilot.net(torch.stack(batch).to(pilot.device)).cpu().numpy())
        return np.concatenate(out)

    rows = read_rows(CROP / 'split.csv')
    train = [r for r in rows if r['split'] in ('train', 'validation')]
    x = embed([Image.open(CROPS / r['image_path']).convert('RGB') for r in train])
    y = np.array([int(r['label']) for r in train])
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1, class_weight='balanced', max_iter=2000).fit(scaler.transform(x), y)

    # The stain limit is the highest response on healthy training photos, never on ramp frames.
    types = PixelTypes(pilot.tr, pilot.device)
    limit = 0.
    for r in train:
        if r['label'] == '0':
            image = Image.open(PHOTOS / r['image_path']).convert('RGB')
            limit = max(limit, types.scores(image, (rounded_region(image) or crop_box(image))[0])['ZW'])
    GRAY_PACK.parent.mkdir(parents=True, exist_ok=False)
    np.savez(GRAY_PACK, mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_[0],
             bias=lr.intercept_[0], stain_threshold=limit)

    # Score through the station's own code path, next to the model used so far.
    sets = {}
    hold = [r for r in rows if r['split'] == 'holdout']
    sets['holdout'] = [(PHOTOS / r['image_path'], int(r['label'])) for r in hold]
    db = sqlite3.connect(f'file:{(STATION / "records.sqlite").as_posix()}?mode=ro', uri=True)
    files = {}
    for (row,) in db.execute('select data from passes'):
        row = json.loads(row)
        files[row['pass_id']] = row.get('image')
    labels = json.loads(LABELS.read_text(encoding='utf-8'))
    for key in ('evening_used_for_selection', 'blind'):
        sets[key] = [(STATION / files[k], v) for k, v in labels[key].items()]
    results = {'stain_threshold': limit, 'train_photos': len(train)}
    for name, engine in ((MODELS[0], pilot), (MODELS[4], Pilot(MODELS[4]))):
        results[name] = {}
        for key, items in sets.items():
            bad = [engine.predict(Image.open(p).convert('RGB'))['decision'] == 'defect' for p, _ in items]
            results[name][key] = counts([v for _, v in items], bad)
    (GRAY_PACK.parent / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
