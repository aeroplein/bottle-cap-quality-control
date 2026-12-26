"""Frozen pilot inference. Run this module to package and replay the 60 held-out images."""
import csv
import json
import hashlib
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from inspection import PROJECT, InspectionService

EXP = PROJECT / "outputs/experiments"
PACK = PROJECT / "outputs/station_resnet_v1.npz"
SSN = EXP / "rampa_epoch_karsilastirmasi_20261211/epoch_10/weights.pt"
CUT = 0.8502403497695923
SURFACE = 1.2229257440567016
MODELS = ("ResNet18", "Combined OR", "SuperSimpleNet", "ResNet18 masked", "ResNet18 gray + contamination",
          "ResNet18 ramp-trained + contamination")
# Offered on the panel: the first one decides by default, the others are the report's comparison models.
DETECTION_MODELS = (MODELS[5], MODELS[0], MODELS[1])
TYPE_MODEL = "Pixel segmentation (surface pit / scratch / surface contamination)"
MASKED_PACK = EXP / "maskeli_resnet18_20261225/model.npz"
GRAY_PACK = EXP / "gri_resnet18_20261225/model.npz"
RAMP_PACK = EXP / "rampa_resnet18_20261225/model.npz"
PIXEL_HEAD = PROJECT / "outputs/kapak_cizik_revize/egitim/resnet18_pixel_head.pt"
# Two heads trained on all 66 annotated photos (experiments/yerel_tur_modeli.py); they only name the type.
TYPE_HEADS = tuple(EXP / f"yerel_tur_20261225/head_base_{seed}.pt" for seed in (0, 1))
PIXEL_TYPES = ("AK", "HS", "ZW")  # pit, scratch, contamination: channel order of the pixel head
FILL = (124, 116, 104)


def mask_background(crop):
    """Crops carry a 1.13 margin around the cap; paint everything outside the cap flat."""
    w, h = crop.size
    dx, dy = w*(1-1.02/1.13)/2, h*(1-1.02/1.13)/2
    keep = Image.new('L', crop.size, 0)
    ImageDraw.Draw(keep).ellipse((dx, dy, w-dx, h-dy), fill=255)
    return Image.composite(crop, Image.new('RGB', crop.size, FILL), keep)


def gray_cap(crop):
    """Hide the background and the cap colour; both changed between training and the ramp."""
    return mask_background(crop.convert('L').convert('RGB'))


class PixelTypes:
    """Local dent/scratch/stain maps, trained on the annotated ramp photos."""

    def __init__(self, transform, device):
        import torch
        from torch import nn
        from torchvision.models import resnet18, ResNet18_Weights
        from torchvision.models.feature_extraction import create_feature_extractor
        self.tr, self.device = transform, device
        self.features = create_feature_extractor(
            resnet18(weights=ResNet18_Weights.IMAGENET1K_V1),
            return_nodes=['layer1', 'layer2', 'layer3']).eval().to(device)

        def load(path):
            head = nn.Sequential(
                nn.Conv2d(448, 48, 1), nn.GroupNorm(8, 48), nn.ReLU(),
                nn.Conv2d(48, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.Conv2d(32, 3, 1)).eval().to(device)
            head.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            return head

        self.head = load(PIXEL_HEAD)
        self.type_heads = [load(path) for path in TYPE_HEADS]

    def scores(self, image, box):
        """Scores of the first head; the stain threshold was set on these."""
        return self.strongest(image, box, [self.head], (480, 640), True)

    def kind(self, image, box):
        """AK, HS, ZW, or 'unknown' when no type responds."""
        logits = self.strongest(image, box, self.type_heads, (240, 320), False)
        best = max(logits, key=logits.get)
        return best if logits[best] >= 0 else 'unknown'

    def heat(self, image, box):
        """Probability map of the predicted type, or of the strongest type at each pixel when unknown."""
        kind = self.kind(image, box)
        maps = np.mean(self.maps(image, self.type_heads, (240, 320), False), 0)
        logits = maps.max(0) if kind == 'unknown' else maps[PIXEL_TYPES.index(kind)]
        return 1/(1+np.exp(-logits))

    def maps(self, image, heads, size, probability):
        import torch
        from torch.nn import functional as F
        x = self.tr(image.convert('RGB').resize((384, 288), Image.Resampling.BILINEAR))
        with torch.inference_mode():
            levels = list(self.features(x[None].to(self.device)).values())
            levels = [F.interpolate(v, size=levels[0].shape[-2:], mode='bilinear', align_corners=False)
                      for v in levels]
            maps = [F.interpolate(head(torch.cat(levels, 1)), size=size, mode='bilinear', align_corners=False)[0]
                    for head in heads]
            return [(m.sigmoid() if probability else m).cpu().numpy() for m in maps]

    def strongest(self, image, box, heads, size, probability):
        """Mean of the strongest 0.5% of cap-surface pixels for each type, averaged over the heads."""
        maps = self.maps(image, heads, size, probability)
        roi = surface_roi(*size, image.size, box)
        k = int(roi.sum())//200
        if k < 1:
            raise ValueError('Could not compute the type scores')
        return {name: float(np.mean([np.partition(m[i][roi], -k)[-k:].mean() for m in maps]))
                for i, name in enumerate(PIXEL_TYPES)}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()[:16]


def package():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    from torchvision.transforms import Compose, Normalize, ToTensor
    import sys
    sys.path.insert(0, str(PROJECT / 'experiments'))
    from rampa_resnet18_pilotu import embed, CROP, CROPS, read_rows
    rows = read_rows(CROP/'split.csv')
    train = [r for r in rows if r['split']=='train' or
             (r['split']=='validation' and r['label']=='1')]
    assert len(train)==106
    w = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=w)
    net.fc = torch.nn.Identity()
    tr = Compose([ToTensor(),Normalize(w.transforms().mean,w.transforms().std)])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = embed(net.eval().to(dev), dev, tr, train, CROPS)
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1,class_weight='balanced',max_iter=2000)
    lr.fit(scaler.transform(x), [int(r['label']) for r in train])
    np.savez(PACK, mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_[0], bias=lr.intercept_[0])


def surface_roi(height, width, size, box):
    """Pixels of a height x width grid that lie inside the inspected cap surface."""
    left,top,right,bottom = box
    y,x = np.indices((height, width))
    x = (x+.5)*size[0]/width
    y = (y+.5)*size[1]/height
    return ((2*x-left-right)/(right-left))**2 + ((2*y-top-bottom)/(bottom-top))**2 <= (.87/1.13)**2


def heat_overlay(image, heat, box, scale=SURFACE):
    """Colour the frame where the model responds; the scale is fixed, not per image."""
    image = image.convert('RGB')
    values = np.asarray(Image.fromarray(np.asarray(heat, np.float32)).resize(image.size, Image.Resampling.BILINEAR))
    strength = np.clip((values-.5*scale)/scale, 0, 1)
    roi = surface_roi(image.height, image.width, image.size, box)
    colour = np.zeros((image.height, image.width, 3), np.float32)
    colour[..., 0] = 255
    colour[..., 1] = 255*(1-strength)
    alpha = (.8*strength*roi)[..., None]
    out = np.asarray(image, np.float32)*(1-alpha) + colour*alpha
    inner = roi.copy()
    for axis in (0, 1):
        for step in (-2, 2):
            inner &= np.roll(roi, step, axis)
    out[roi & ~inner] = 255
    return Image.fromarray(out.astype(np.uint8))


class Pilot:
    def __init__(self, name):
        import torch
        self.name = name
        self.version = 'ramp-v1'
        self.types = None
        if name not in MODELS:
            raise ValueError(name)
        if name == MODELS[2]:
            self.old = InspectionService()
            self.old.load_model()
            self.version += '-' + digest(self.old.checkpoint)
            return
        from torchvision.models import resnet18, ResNet18_Weights
        from torchvision.transforms import Compose, Normalize, ToTensor
        w = ResNet18_Weights.IMAGENET1K_V1
        self.tr = Compose([ToTensor(),Normalize(w.transforms().mean,w.transforms().std)])
        self.net = resnet18(weights=w)
        self.net.fc = torch.nn.Identity()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.net.eval().to(self.device)
        pack = {MODELS[3]: MASKED_PACK, MODELS[4]: GRAY_PACK, MODELS[5]: RAMP_PACK}.get(name, PACK)
        with np.load(pack) as data:
            self.params = dict(data)
        self.version += '-' + digest(pack)
        if name in MODELS[4:]:
            self.types = PixelTypes(self.tr, self.device)
            self.version += '-' + digest(PIXEL_HEAD)
        if name == MODELS[1]:
            from prototype import new_model
            cfg = json.loads((PROJECT/'config.json').read_text(encoding='utf8'))
            self.ssn = new_model({**cfg,'checkpoint':str(SSN)},checkpoint=True).eval()
            self.version += '-' + digest(SSN)
        elif name not in MODELS[4:] and SSN.is_file():
            # ResNet18 mode: loaded for the heatmap only, never for the decision.
            from prototype import new_model
            cfg = json.loads((PROJECT/'config.json').read_text(encoding='utf8'))
            self.ssn = new_model({**cfg,'checkpoint':str(SSN)},checkpoint=True).eval()

    def resnet_score(self, crop):
        x = self.net(self.tr(crop)[None].to(self.device))[0].cpu().numpy()
        params = self.params
        logit = ((x - params['mean']) / params['scale']) @ params['coef'] + params['bias']
        return float(1 / (1 + np.exp(-logit)))

    def surface_heatmap(self, image):
        full = self.tr(image.resize((256, 256), Image.Resampling.BILINEAR))
        return self.ssn(full[None].to(next(self.ssn.parameters()).device))[0][0, 0].cpu().numpy()

    def display_heat(self, image):
        """heat_overlay arguments for the frame just predicted, or None. Call after the decision is sent."""
        if self.name in MODELS[4:]:
            # The type model also responds to lettering, so an accepted cap gets no defect map.
            if self.last_box is None or not self.last_bad:
                return None
            # Probabilities: colour starts at 1/3 and is full at 1.
            return self.types.heat(image, self.last_box), self.last_box, 2/3
        if self.last_heat is None and self.last_box is not None and hasattr(self, 'ssn'):
            import torch
            with torch.inference_mode():
                self.last_heat = (self.surface_heatmap(image), self.last_box)
        return self.last_heat

    def defect_type(self, image):
        """Type of the frame just rejected. Every inspection model uses the same local type model."""
        if self.types is None:
            import torch
            from torchvision.transforms import Compose, Normalize, ToTensor
            self.types = PixelTypes(Compose([ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225])]),
                                    'cuda' if torch.cuda.is_available() else 'cpu')
        box = self.last_box
        if box is None:
            from experiments.rampa_kapak_kirp import crop_box
            from ramp_region import rounded_region
            box = (rounded_region(image) or crop_box(image))[0]
        return self.types.kind(image, box)

    def predict(self, image):
        import torch
        self.last_heat = self.last_box = None
        self.last_bad = False
        if self.name == MODELS[2]:
            decision, score, threshold, *_ = self.old.classify(image)
            if decision not in ('ok','defect'):
                raise ValueError('No valid threshold')
            return dict(decision=decision,score=score,threshold=threshold)
        from experiments.rampa_kapak_kirp import crop_box
        from ramp_region import rounded_region
        region = rounded_region(image)
        box, support, edge = region or crop_box(image)
        self.last_box = box
        # Match the JPEG conversion used when exporting training crops.
        buf = BytesIO()
        image.crop(box).convert('RGB').save(buf,format='JPEG',quality=95)
        crop = Image.open(buf).convert('RGB')
        if self.name == MODELS[3]:
            crop = mask_background(crop)
        elif self.name in MODELS[4:]:
            crop = gray_cap(crop)
        crop = ImageOps.pad(crop,(224,224),Image.Resampling.BILINEAR,color=FILL)
        with torch.inference_mode():
            score = self.resnet_score(crop)
            if not np.isfinite(score):
                raise ValueError('Invalid score')
            result = dict(score=score,threshold=0.5,edge=int(edge),crop_box=box,
                          crop_method='rounded' if region else 'pilot')
            result['rim_score' if region else 'edge_support'] = round(support, 3)
            if self.name == MODELS[1]:
                heat = self.surface_heatmap(image)
                self.last_heat = (heat, box)
                values = heat[surface_roi(*heat.shape, image.size, box)]
                k = heat.size//100
                if len(values)<k or not np.isfinite(values).all():
                    raise ValueError('Could not compute the surface score')
                result.update(surface=float(np.partition(values,-k)[-k:].mean()),
                              surface_threshold=SURFACE,threshold=CUT)
            bad = score>=result['threshold'] or result.get('surface',-1)>=SURFACE
            if self.name in MODELS[4:]:
                # Gray hides coloured ink, so the stain map can also reject.
                kinds = self.types.scores(image, box)
                limit = float(self.params['stain_threshold'])
                result.update(stain=kinds['ZW'], stain_threshold=limit)
                bad = bad or kinds['ZW'] > limit
            self.last_bad = bool(bad)
            return dict(result,decision='defect' if bad else 'ok')


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    package()
    model = Pilot('Combined OR')
    data = json.loads(next((PROJECT/'outputs').glob('Rapor_4_Gor*json')).read_text(encoding='utf8'))
    rows = []
    for r in data['kayitlar']:
        if r['deney_grubu']!='rampa_pilotu_test':
            continue
        with Image.open(PROJECT/r['dosya_yolu']) as img:
            v = model.predict(img.convert('RGB'))
        ref = r['model_sonuclari']
        rows.append(dict(id=r['goruntu_id'],**v,
            res_match=int((v['score']>=.5)==(ref['resnet18_050']['karar']=='kusurlu')),
            or_match=int((v['decision']=='defect')==(ref['birlesik_or']['karar']=='kusurlu')),
            surface_ref=ref['ssn_kapak_yuzeyi']['skor']))
    with (PROJECT/'outputs/station_replay.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(r['res_match'] for r in rows),sum(r['or_match'] for r in rows))
