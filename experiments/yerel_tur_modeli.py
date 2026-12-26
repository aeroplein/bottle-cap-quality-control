"""Train the local dent/scratch/stain head and compare recipes with grouped cross-validation.

    python experiments/yerel_tur_modeli.py cv RECIPE SEED     out-of-fold scores of the 66 annotated photos
    python experiments/yerel_tur_modeli.py fit RECIPE SEED    final head on all 66 photos
Recipes: base (as the first head), neg (+ healthy photos as empty masks, flips), aug (neg + colour/light changes).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments')]
from local_rle import decode_mask
from ramp_region import rounded_region
from rampa_kapak_kirp import crop_box
from station_model import surface_roi

OUT = ROOT/'outputs/experiments/yerel_tur_20261225'
TYPES = ('AK', 'HS', 'ZW')
SIZE = (240, 320)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MEAN = torch.tensor([.485, .456, .406], device=DEV)[None, :, None, None]
STD = torch.tensor([.229, .224, .225], device=DEV)[None, :, None, None]


def new_head():
    return nn.Sequential(nn.Conv2d(448, 48, 1), nn.GroupNorm(8, 48), nn.ReLU(),
                         nn.Conv2d(48, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                         nn.Conv2d(32, 3, 1)).to(DEV)


def read(path):
    with Image.open(path) as image:
        image = image.convert('RGB')
        small = np.asarray(image.resize((384, 288), Image.Resampling.BILINEAR))
        box = (rounded_region(image) or crop_box(image))[0]
        return small, surface_roi(*SIZE, image.size, box)


def load():
    coco = json.loads((ROOT/'outputs/kapak_cizik_revize/_annotations.coco.json').read_text(encoding='utf-8-sig'))
    split = json.loads((ROOT/'outputs/experiments/grouped_20261213/split.json').read_text())
    groups = {r['image_path']: r['group'] for r in split}
    names, photos, rois, masks = [], [], [], []
    for entry in coco['images']:
        name = 'kusurlu/'+entry['extra']['name']
        mask = np.zeros((3, 480, 640), np.uint8)
        for a in coco['annotations']:
            if a['image_id'] == entry['id']:
                mask[a['category_id']-1] |= decode_mask(a['segmentation'])
        small, roi = read(ROOT/'outputs/kapak_veri'/name)
        names.append(name); photos.append(small); rois.append(roi); masks.append(mask)
    healthy = [ROOT/'outputs/kapak_veri'/r['image_path'] for r in split if r['label'] == '0'][::2]
    frames = json.loads((ROOT/'experiments/rampa_etiketleri_20261225.json').read_text(encoding='utf8'))['frames']
    healthy += [ROOT/f"outputs/station/{f['pass_id']}.png" for f in frames if f['label'] == 'ok'][::3]
    empty = [read(p)[0] for p in healthy]
    tensor = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).to(DEV)
    masks = F.interpolate(torch.from_numpy(np.stack(masks)).float(), SIZE, mode='area').to(DEV)
    return names, np.array([groups[n] for n in names]), tensor(photos), masks, np.stack(rois), tensor(empty)


def features(net, x):
    levels = list(net((x-MEAN)/STD).values())
    return torch.cat([F.interpolate(v, size=levels[0].shape[-2:], mode='bilinear', align_corners=False)
                      for v in levels], 1)


def train(net, photos, masks, empty, recipe, seed, epochs=25):
    torch.manual_seed(seed)
    head = new_head()
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    pos = masks.mean((0, 2, 3)).clamp_min(.001).rsqrt()[None, :, None, None]
    n = len(photos)
    for _ in range(epochs):
        x, y = photos, masks
        if recipe != 'base':
            pick = torch.randperm(len(empty), device=DEV)[:n//2]
            x = torch.cat([photos, empty[pick]])
            y = torch.cat([masks, masks.new_zeros(len(pick), *masks.shape[1:])])
        for b in torch.randperm(len(x), device=DEV).split(4):
            image, target = x[b].float()/255, y[b]
            if recipe != 'base':
                for dim in (2, 3):
                    flip = (torch.rand(len(b), device=DEV) < .5)[:, None, None, None]
                    image = torch.where(flip, image.flip(dim), image)
                    target = torch.where(flip, target.flip(dim), target)
            if recipe == 'aug':
                r = lambda c, low, high: low+(high-low)*torch.rand(len(b), c, 1, 1, device=DEV)
                gray = image.mean(1, keepdim=True)
                mix = r(1, 0, 1)*(torch.rand(len(b), 1, 1, 1, device=DEV) < .5)
                image = ((image*(1-mix)+gray*mix)*r(3, .8, 1.2)*r(1, .7, 1.3)).clamp(0, 1)
            with torch.no_grad():
                f = features(net, image)
            logits = F.interpolate(head(f), size=SIZE, mode='bilinear', align_corners=False)
            p = logits.sigmoid()
            dims = (0, 2, 3)
            dice = 1-((2*(p*target).sum(dims)+1)/((p+target).sum(dims)+1)).mean()
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos)+dice
            opt.zero_grad(); loss.backward(); opt.step()
    return head.eval()


@torch.no_grad()
def pooled(net, head, photos, rois):
    """Mean logit of the strongest 0.5% of cap-surface pixels for each type."""
    rows = []
    for x, roi in zip(photos, rois):
        maps = F.interpolate(head(features(net, x[None].float()/255)), size=SIZE, mode='bilinear',
                             align_corners=False)[0].cpu().numpy()
        k = int(roi.sum())//200
        rows.append([float(np.partition(m[roi], -k)[-k:].mean()) for m in maps])
    return rows


def main():
    mode, recipe, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    torch.hub.set_dir(str(ROOT/'model-cache/hub'))
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    names, groups, photos, masks, rois, empty = load()
    net = create_feature_extractor(resnet18(weights=ResNet18_Weights.IMAGENET1K_V1),
                                   return_nodes=['layer1', 'layer2', 'layer3']).eval().to(DEV)
    if mode == 'fit':
        head = train(net, photos, masks, empty, recipe, seed)
        torch.save(head.state_dict(), OUT/f'head_{recipe}_{seed}.pt')
        return
    truth = [[t for t, m in zip(TYPES, mask) if m.any()] for mask in masks]
    from sklearn.model_selection import StratifiedGroupKFold
    # The folds stay the same for every seed, so recipes and seeds see the same photos.
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(names, [t[0] for t in truth], groups)
    scores = [None]*len(names)
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
        head = train(net, photos[tr], masks[tr], empty, recipe, seed)
        for i, row in zip(te, pooled(net, head, photos[te], rois[te])):
            scores[i] = row
    (OUT/f'cv_{recipe}_{seed}.json').write_text(json.dumps(
        [dict(name=n, group=int(g), truth=t, logits=s) for n, g, t, s in zip(names, groups, truth, scores)], indent=1))
    hit = sum(TYPES[int(np.argmax(s))] in t for s, t in zip(scores, truth))
    print(recipe, seed, 'dogru', hit, '/', len(names))


if __name__ == '__main__':
    main()
