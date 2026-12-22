"""Frozen pilot inference. Run this module to package and replay the 60 held-out images."""
import csv
import json
import hashlib
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from inspection import PROJECT, InspectionService

EXP = PROJECT / "outputs/experiments"
PACK = PROJECT / "outputs/station_resnet_v1.npz"
SSN = EXP / "rampa_epoch_karsilastirmasi_20261211/epoch_10/weights.pt"
CUT = 0.8502403497695923
SURFACE = 1.2229257440567016
MODELS = ("ResNet18", "Combined OR", "SuperSimpleNet")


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


class Pilot:
    def __init__(self, name):
        import torch
        self.name = name
        self.version = 'ramp-v1'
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
        with np.load(PACK) as data:
            self.params = dict(data)
        self.version += '-' + digest(PACK)
        if name == MODELS[1]:
            from prototype import new_model
            cfg = json.loads((PROJECT/'config.json').read_text(encoding='utf8'))
            self.ssn = new_model({**cfg,'checkpoint':str(SSN)},checkpoint=True).eval()
            self.version += '-' + digest(SSN)

    def resnet_score(self, crop):
        x = self.net(self.tr(crop)[None].to(self.device))[0].cpu().numpy()
        params = self.params
        logit = ((x - params['mean']) / params['scale']) @ params['coef'] + params['bias']
        return float(1 / (1 + np.exp(-logit)))

    def surface_heatmap(self, image):
        full = self.tr(image.resize((256, 256), Image.Resampling.BILINEAR))
        return self.ssn(full[None].to(next(self.ssn.parameters()).device))[0][0, 0].cpu().numpy()

    def predict(self, image):
        import torch
        if self.name == MODELS[2]:
            decision, score, threshold, *_ = self.old.classify(image)
            if decision not in ('ok','defect'):
                raise ValueError('No valid threshold')
            return dict(decision=decision,score=score,threshold=threshold)
        from experiments.rampa_kapak_kirp import crop_box
        from ramp_region import rounded_region
        region = rounded_region(image)
        box, support, edge = region or crop_box(image)
        # Match the JPEG conversion used when exporting training crops.
        buf = BytesIO()
        image.crop(box).convert('RGB').save(buf,format='JPEG',quality=95)
        crop = ImageOps.pad(Image.open(buf),(224,224),Image.Resampling.BILINEAR,color=(124,116,104))
        with torch.inference_mode():
            score = self.resnet_score(crop)
            if not np.isfinite(score):
                raise ValueError('Invalid score')
            result = dict(score=score,threshold=0.5,edge=int(edge),crop_box=box,
                          crop_method='rounded' if region else 'pilot')
            result['rim_score' if region else 'edge_support'] = round(support, 3)
            if self.name == MODELS[1]:
                heat = self.surface_heatmap(image)
                left,top,right,bottom = box
                y,x = np.indices(heat.shape)
                x = (x+.5)*image.width/heat.shape[1]
                y = (y+.5)*image.height/heat.shape[0]
                roi = ((2*x-left-right)/(right-left))**2 + ((2*y-top-bottom)/(bottom-top))**2
                values = heat[roi <= (.87/1.13)**2]
                k = heat.size//100
                if len(values)<k or not np.isfinite(values).all():
                    raise ValueError('Could not compute the surface score')
                result.update(surface=float(np.partition(values,-k)[-k:].mean()),
                              surface_threshold=SURFACE,threshold=CUT)
            bad = score>=result['threshold'] or result.get('surface',-1)>=SURFACE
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
