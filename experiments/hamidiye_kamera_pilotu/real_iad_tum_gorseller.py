"""Exploratory fit on all supplied normal images; evaluate all supplied files in-sample."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prototype import ImageDataset, Sample, device_for, infer, load_config, new_model, official_training_loss

DATA = Path.home() / 'OneDrive/Resimler/Film Rulosu/dataset-bottlecap'
SOURCE = ROOT / 'outputs/experiments/epochs_5_10_30_fixed_lr_20261025/checkpoints/epoch_030'
OUT = ROOT / 'outputs/experiments/hamidiye_real_iad_tum_gorseller_20261208'
DEFECT = 'kusurlu-guzelpinar-cizik-ezik.jpeg'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    files = sorted(DATA.glob('*.jpeg'))
    assert len(files) == 18 and (DATA / DEFECT) in files
    originals = {name: sha(SOURCE / name) for name in ['weights.pt', 'training.json']}
    unique, duplicates = {}, {}
    for path in files:
        if path.name == DEFECT:
            continue
        with Image.open(path) as image:
            rgb = image.convert('RGB')
            key = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if key in unique:
            duplicates[path.name] = unique[key].name
        else:
            unique[key] = path
    samples = [Sample(p, None, 0, 'OK', p.name, 'C1', 'train') for p in unique.values()]
    OUT.mkdir(parents=True, exist_ok=False)
    initial = OUT / 'baslangic'
    initial.mkdir()
    for name in originals:
        shutil.copy2(SOURCE / name, initial / name)
    config = load_config(ROOT / 'config.json')
    config.update(epochs=5, checkpoint=str(initial / 'weights.pt'))
    torch.hub.set_dir(str(ROOT / 'model-cache/hub'))
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    model = new_model(config, checkpoint=True)
    optimizer, scheduler = model.get_optimizers()
    loader = DataLoader(ImageDataset(samples, config['image_size']), batch_size=config['batch_size'], shuffle=True)
    history = []
    for epoch in range(5):
        model.train()
        losses = []
        for images, _ in loader:
            optimizer.zero_grad()
            loss = official_training_loss(model, images.to(device_for(config)))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        history.append(float(np.mean(losses)))
        print(f'Epoch {epoch+1}: {history[-1]:.6f}', flush=True)
    model.eval()
    updated = OUT / 'guncellenmis'
    model.save_model(updated)
    scores = {}
    for path in files:
        with Image.open(path) as image:
            score, heat, _, _ = infer(model, image, config)
        scores[path.name] = {'score': score, 'heatmap_ge_099_percent': 100 * float((heat >= .99).mean())}
    threshold = float(np.quantile([scores[p.name]['score'] for p in unique.values()], .99))
    for result in scores.values():
        result['prediction'] = 'kusurlu' if result['score'] >= threshold else 'normal'
    assert originals == {name: sha(SOURCE / name) for name in originals}
    result = {'source_sha256': originals, 'training_unique_files': [p.name for p in unique.values()],
              'duplicate_files': duplicates, 'excluded_defect_file': DEFECT, 'epochs': 5, 'loss': history,
              'threshold': threshold, 'threshold_basis': '99th percentile of same normal images used for training; not independent',
              'scores': scores, 'physical_cap_identity_verified': False}
    (updated / 'training.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
