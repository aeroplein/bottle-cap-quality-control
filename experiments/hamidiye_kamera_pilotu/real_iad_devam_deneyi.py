"""Continue a copied Real-IAD detector on the previous normal-only camera pilot."""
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
from prototype import (ImageDataset, Sample, device_for, infer, load_config, new_model,
                       official_training_loss, train_validation_split)

DATA = Path.home() / 'OneDrive/Resimler/Film Rulosu/dataset-bottlecap'
SOURCE = ROOT / 'outputs/experiments/epochs_5_10_30_fixed_lr_20261025/checkpoints/epoch_030'
OUT = ROOT / 'outputs/experiments/hamidiye_real_iad_devam_20261208'
NAMES = ['demo-altın.jpeg', 'demo-erikli.jpeg', 'demo-hamidiye.jpeg',
         'demo-hayat-üstten.jpeg', 'demo-hayat2.jpeg', 'demo-kirmizi.jpeg'] + [
    f'WhatsApp Image 2026-12-08 at {t}.jpeg' for t in
    ['16.35.19', '16.40.50', '16.41.28', '16.57.06']]
TESTS = [('normal', 'WhatsApp Image 2026-12-08 at 16.56.36.jpeg'),
         ('kusurlu', 'kusurlu-guzelpinar-cizik-ezik.jpeg')]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    assert all((DATA / name).is_file() for name in NAMES + [n for _, n in TESTS])
    OUT.mkdir(parents=True, exist_ok=False)
    initial = OUT / 'baslangic'
    initial.mkdir()
    for name in ['weights.pt', 'training.json']:
        shutil.copy2(SOURCE / name, initial / name)
    hashes = {name: digest(SOURCE / name) for name in ['weights.pt', 'training.json']}
    config = load_config(ROOT / 'config.json')
    config.update(epochs=5, validation_fraction=0.2, checkpoint=str(initial / 'weights.pt'))
    torch.hub.set_dir(str(ROOT / 'model-cache/hub'))
    samples = [Sample(DATA / name, None, 0, 'OK', name, 'C1', 'train') for name in NAMES]
    train, val = train_validation_split(samples, config)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    model = new_model(config, checkpoint=True)
    initial_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                     if not k.startswith('feature_extractor')}
    optimizer, scheduler = model.get_optimizers()
    loader = DataLoader(ImageDataset(train, config['image_size']), batch_size=config['batch_size'], shuffle=True)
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
        print(f'Epoch {epoch+1}: loss={history[-1]:.6f}', flush=True)
    model.eval()
    updated = OUT / 'guncellenmis'
    model.save_model(updated)
    def score(name):
        with Image.open(DATA / name) as image:
            s, heat, _, _ = infer(model, image, config)
        return {'score': s, 'heatmap_ge_099_percent': 100 * float((heat >= 0.99).mean())}
    validation = {s.image.name: score(s.image.name) for s in val}
    threshold = float(np.quantile([v['score'] for v in validation.values()], config['normal_false_positive_quantile']))
    tests = {}
    for expected, name in TESTS:
        result = score(name)
        result.update(expected=expected, prediction='kusurlu' if result['score'] >= threshold else 'normal')
        tests[name] = result
    changed = sum(not torch.equal(initial_state[k], v.detach().cpu()) for k, v in model.state_dict().items() if k in initial_state)
    assert hashes == {name: digest(SOURCE / name) for name in hashes}
    results = {'source_sha256': hashes, 'train': [s.image.name for s in train], 'validation': validation,
               'threshold': threshold, 'history': history, 'changed_state_tensors': changed, 'tests': tests,
               'notes': 'Optimizer initialized anew; checkpoint includes adaptor and discriminator, ImageNet backbone loaded separately.'}
    (updated / 'training.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
