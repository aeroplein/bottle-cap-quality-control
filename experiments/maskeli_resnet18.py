"""Train a separate ResNet18 head that sees only the cap; the station does not load it."""
import json, sys, sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rampa_resnet18_pilotu import metrics
from rampa_veri_tanilama import CROP, CROPS, read_rows
from station_model import FILL, PACK, PROJECT, Pilot, mask_background as mask
from ramp_region import rounded_region
from rampa_kapak_kirp import crop_box

OUTPUT = PROJECT / 'outputs/experiments/maskeli_resnet18_20261225'


def station_crop(image):
    box = (rounded_region(image) or crop_box(image))[0]
    buf = BytesIO()
    image.crop(box).save(buf, format='JPEG', quality=95)
    return Image.open(buf).convert('RGB')


def main():
    pilot = Pilot('ResNet18')

    def embed(crops):
        out = []
        with torch.inference_mode():
            for start in range(0, len(crops), 16):
                batch = [pilot.tr(ImageOps.pad(c, (224, 224), Image.Resampling.BILINEAR, color=FILL))
                         for c in crops[start:start + 16]]
                out.append(pilot.net(torch.stack(batch).to(pilot.device)).cpu().numpy())
        return np.concatenate(out)

    rows = read_rows(CROP / 'split.csv')
    train = [r for r in rows if r['split'] == 'train' or (r['split'] == 'validation' and r['label'] == '1')]
    hold = [r for r in rows if r['split'] == 'holdout']
    load = lambda subset: [Image.open(CROPS / r['image_path']).convert('RGB') for r in subset]
    y = np.array([int(r['label']) for r in train])
    yh = np.array([int(r['label']) for r in hold])

    db = sqlite3.connect(f'file:{(PROJECT / "outputs/station/records.sqlite").as_posix()}?mode=ro', uri=True)
    live = [json.loads(r[-1]) for r in db.execute('select * from passes')]
    live = [r for r in live if r.get('image') and (PROJECT / 'outputs/station' / r['image']).is_file()]
    labelled = [r for r in live if r.get('truth') in ('ok', 'defect')]
    today = sorted((r for r in live if r.get('triggered_at', '') >= '2026-12-25'), key=lambda r: r['triggered_at'])
    frames = lambda subset: [station_crop(Image.open(PROJECT / 'outputs/station' / r['image']).convert('RGB'))
                             for r in subset]
    sets = {'holdout': load(hold), 'ramp_labelled': frames(labelled), 'today': frames(today)}
    labels = {'holdout': yh, 'ramp_labelled': np.array([int(r['truth'] == 'defect') for r in labelled])}

    results, models = {}, {}
    for name, prepare in (('current_style', lambda c: c), ('masked', mask)):
        x = embed([prepare(c) for c in load(train)])
        scaler = StandardScaler().fit(x)
        lr = LogisticRegression(C=1, class_weight='balanced', max_iter=2000).fit(scaler.transform(x), y)
        models[name] = dict(mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_[0], bias=lr.intercept_[0])
        results[name] = {}
        for key, crops in sets.items():
            if not crops:
                results[name][key] = "no frames"
                continue
            p = lr.predict_proba(scaler.transform(embed([prepare(c) for c in crops])))[:, 1]
            if key == 'today':
                results[name][key] = {r['triggered_at'][11:19]: round(float(v), 3) for r, v in zip(today, p)}
            elif len(set(labels[key])) == 2:
                results[name][key] = metrics(labels[key], p, .5)
            else:
                results[name][key] = f'only one class, {len(p)} frames'

    # Sanity check: the unmasked refit must reproduce the model the station uses.
    with np.load(PACK) as data:
        results['refit_max_coef_delta_vs_station'] = float(np.abs(data['coef'] - models['current_style']['coef']).max())
    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.savez(OUTPUT / 'model.npz', **models['masked'])
    sheet = Image.new('RGB', (224 * 6, 224 * 2), 'white')
    for i, c in enumerate((sets['today'] * 2)[-12:]):
        sheet.paste(ImageOps.pad(mask(c), (224, 224), color=FILL), ((i % 6) * 224, (i // 6) * 224))
    sheet.save(OUTPUT / 'masked_examples.png')
    (OUTPUT / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
