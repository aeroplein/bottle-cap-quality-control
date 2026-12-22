from pathlib import Path
import csv,json,hashlib,random,collections,sys
import numpy as np,cv2
P=Path('outputs/experiments')
O=P/'grouped_20261213'
O.mkdir(exist_ok=True)
C=P/'rampa_kirpim_20261211'
D=Path('outputs/kapak_veri')
def rows(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(p,x):
    (O/p).write_text(json.dumps(x,indent=2))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
ann=Path('outputs/kapak_cizik_revize/_annotations.coco.json')
d=json.loads(ann.read_text(encoding='utf-8-sig'))
ids={'kusurlu/'+i['extra']['name']:i['id'] for i in d['images']}
assert len(ids)==len(d['images'])
r=sorted(rows(P/'rampa_kirpim_egitim_20261211/split.csv'),key=lambda x:(len(Path(x['image_path']).stem)>3,x['image_path'].split('/')[1]))
r=[x for x in r if x['split']!='excluded_repeat']
paths=[x['image_path'] for x in r]
assert set(ids)<=set(paths)
n=len(r)
g=np.arange(n)
def join(i,j):
    g[g==g[i]]=g[j]
z=[]
for i,x in enumerate(r):
    p=paths[i]
    assert digest(D/p)==x['sha256'] and digest(C/p)==x['input_sha256']
    z.append(cv2.resize(cv2.imread(str(C/p),0),(64,64),interpolation=cv2.INTER_AREA).astype(float))
    if i<126:
        assert len(Path(p).stem)==3
        join(i,i//8*8)
    else:join(i,126+(i-126)//4*4)
edges=[]
for i in range(n):
    for j in range(i):
        diff=np.abs(z[i]-z[j]).mean()
        if diff<=3.5 or any(r[i][k]==r[j][k] for k in ('sha256','input_sha256')):
            join(i,j)
            edges.append([paths[i],paths[j],diff])
F=[]
for i,p in enumerate(paths):
    a={v['category_id'] for v in d['annotations'] if v['image_id']==ids.get(p)}
    F.append([r[i]['label']=='0',r[i]['label']=='1',p in ids,1 in a,2 in a,3 in a,i<126 and r[i]['label']=='1'])
F=np.array(F,int)
groups,index=np.unique(g,return_inverse=True)
G=np.stack([F[g==v].sum(0) for v in groups])
rng=np.random.default_rng(42)
target=np.array([.6,.2,.2])[:,None]*F.sum(0)
best=np.inf
for _ in range(100):
    q=rng.choice(3,(1000,len(G)),p=[.6,.2,.2])
    counts=np.stack([(q==k)@G for k in range(3)],1)
    loss=(((counts-target)/target)**2).sum((1,2))+100*(counts<1).sum((1,2))
    if loss.min()<best:
        best=loss.min()
        split=q[loss.argmin()][index]
names=['train','validation','test']
for k,name in enumerate(names):
    print(name,F[split==k].sum(0))
    assert F[split==k].sum(0).min()>0
manifest=[dict(x,split=names[split[i]],group=int(g[i]),mask_id=ids.get(paths[i])) for i,x in enumerate(r)]
if (O/'split.json').exists():assert json.loads((O/'split.json').read_text())==manifest
else:
    save('split.json',manifest)
    save('audit.json',dict(edges=edges,annotation_sha256=digest(ann),groups=len(G)))
import torch,torchvision.models as M
from torch import nn
import torch.nn.functional as fn
from sklearn.metrics import average_precision_score as ap,roc_auc_score,confusion_matrix,roc_curve
torch.hub.set_dir('model-cache/hub')
torch.set_num_threads(3)
dev='cuda'
def norm(a):
    return (torch.tensor(np.stack(a),device=dev).permute(0,3,1,2)/255.-torch.tensor([.485,.456,.406],device=dev)[None,:,None,None])/torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
def pad(p):
    from PIL import Image,ImageOps
    return np.array(ImageOps.pad(Image.open(C/p).convert('RGB'),(224,224),color=(124,116,104)))
def augment(x,y,gen):
    for dim in [2,3]:
        f=torch.tensor(gen.random(len(x))<.5,device=dev)[:,None,None,None]
        x=torch.where(f,x.flip(dim),x)
        if y is not None:y=torch.where(f,y.flip(dim),y)
    return x,y
def classify():
    X=norm([pad(p) for p in paths])
    Y=torch.tensor(F[:,1],device=dev,dtype=torch.float)
    tr,va,te=[np.where(split==k)[0] for k in range(3)]
    weight=(1-Y[tr]).sum()/Y[tr].sum()
    for model in ('resnet18','efficientnet_b0','mobilenet_v3_small'):
        for seed in (42,43,44):
            key=f'{model}_{seed}'
            if (O/(key+'.json')).exists():continue
            torch.manual_seed(seed)
            gen=np.random.default_rng(seed)
            net=getattr(M,model)(weights='IMAGENET1K_V1')
            if model=='resnet18':
                size=net.fc.in_features
                net.fc=nn.Identity()
            else:
                size=next(m.in_features for m in net.classifier if isinstance(m,nn.Linear))
                net.classifier=nn.Identity()
            net=net.to(dev).eval()
            head=nn.Linear(size,1).to(dev)
            opt=torch.optim.AdamW([dict(params=net.parameters(),lr=.0001),dict(params=head.parameters(),lr=.001)])
            def score(idx):
                with torch.no_grad():
                    return torch.cat([head(net(X[b])).flatten() for b in np.array_split(idx,3)]).cpu().numpy()
            best=-1
            hist=[]
            for epoch in range(8):
                for b in np.array_split(gen.permutation(tr),8):
                    x,_=augment(X[b],None,gen)
                    loss=fn.binary_cross_entropy_with_logits(head(net(x)).flatten(),Y[b],pos_weight=weight)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                v=score(va)
                a=roc_auc_score(F[va,1],v)
                hist.append(float(a))
                if a>best:
                    best=a
                    ep=epoch+1
                    val=v
                    torch.save((net.state_dict(),head.state_dict()),O/(key+'.pt'))
            f,t,th=roc_curve(F[va,1],val,drop_intermediate=False)
            cut=float(th[1:][np.argmax((t-f)[1:].round(10))])
            w,h=torch.load(O/(key+'.pt'),weights_only=True)
            net.load_state_dict(w)
            head.load_state_dict(h)
            s=score(te)
            y=F[te,1]
            result=dict(epoch=ep,validation_auc=hist,threshold=cut,auc=float(roc_auc_score(y,s)),ap=float(ap(y,s)),cm=confusion_matrix(y,s>=cut).tolist(),scores={paths[i]:float(j) for i,j in zip(te,s)},validation={paths[i]:float(j) for i,j in zip(va,val)})
            print(key,ep,result['auc'],result['cm'])
            save(key+'.json',result)
if 'cls' in sys.argv:classify()
def segment():
    from torchvision.models.feature_extraction import create_feature_extractor
    import zipfile
    from local_rle import decode_mask
    archive=zipfile.ZipFile(next(ann.parent.glob('*.zip')))
    assert json.loads(archive.read('train/_annotations.coco.json'))==d
    photos=[]
    masks=[]
    roles=[]
    for entry in d['images']:
        path='kusurlu/'+entry['extra']['name']
        roles.append(split[paths.index(path)])
        im=cv2.imdecode(np.frombuffer(archive.read('train/'+entry['file_name']),np.uint8),1)
        assert im.shape==(480,640,3)
        photos.append(im[:,:,::-1])
        m=np.zeros((3,480,640),np.uint8)
        for a in d['annotations']:
            if a['image_id']==entry['id']:
                m[a['category_id']-1]|=decode_mask(a['segmentation'])
        masks.append(m)
    Y=torch.tensor(np.stack(masks),device=dev)
    tr,va,te=[np.where(np.array(roles)==k)[0] for k in range(3)]
    net=create_feature_extractor(M.resnet18(weights='IMAGENET1K_V1'),return_nodes=['layer1','layer2','layer3']).eval().requires_grad_(False).cuda()
    def forward(x):
        a,b,c=net(x).values()
        return head(torch.cat([a,fn.interpolate(b,scale_factor=2,mode='bilinear'),fn.interpolate(c,scale_factor=4,mode='bilinear')],1))
    for width in (384,640):
        X=norm([cv2.resize(p,(width,width*3//4),interpolation=cv2.INTER_AREA) for p in photos])
        for flip in (False,True):
            for seed in (42,43,44):
                key=f'pixel_{width}_{int(flip)}_{seed}'
                if (O/(key+'.json')).exists():continue
                torch.manual_seed(seed)
                gen=np.random.default_rng(seed)
                aug=np.random.default_rng(seed+1)
                head=nn.Sequential(nn.Conv2d(448,48,1),nn.ReLU(),nn.Conv2d(48,3,1)).cuda()
                opt=torch.optim.AdamW(head.parameters(),lr=.003)
                for epoch in range(12):
                    for b in np.array_split(gen.permutation(tr),8):
                        x,y=X[b],Y[b].float()
                        if flip:x,y=augment(x,y,aug)
                        s=forward(x)
                        target=fn.interpolate(y,size=s.shape[-2:],mode='area')
                        loss=fn.binary_cross_entropy_with_logits(s,target,pos_weight=torch.full((3,1,1),40.,device=dev))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                torch.save(head.state_dict(),O/(key+'.pt'))
                @torch.no_grad()
                def evaluate(idx):
                    out=torch.cat([fn.interpolate(forward(X[b]),size=(480,640),mode='bilinear') for b in np.array_split(idx,3)])
                    scores=[]
                    for j in range(3):
                        truth=Y[idx,j].flatten().cpu().numpy()
                        pred=out[:,j].flatten().cpu().numpy()
                        scores.append(float(ap(truth,pred)))
                    return scores+[float(np.mean(scores))]
                result=dict(validation=evaluate(va),test=evaluate(te))
                print(key,result)
                save(key+'.json',result)
if 'seg' in sys.argv:segment()
def control():
    from PIL import Image,ImageOps
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    width=min(96,min(int(x['left']) for x in rows(C/'kirpma_kaydi.csv')))
    assert width>0
    net=M.resnet18(weights='IMAGENET1K_V1')
    net.fc=nn.Identity()
    net.eval().cuda()
    tr,va,te=[np.where(split==k)[0] for k in range(3)]
    def strip(p):
        im=Image.open(D/p).convert('RGB')
        return np.array(ImageOps.pad(im.crop((0,0,width,im.height)),(224,224),color=(124,116,104)))
    for name,read in [('background',strip),('frozen',pad)]:
        with torch.no_grad():
            x=torch.cat([net(norm([read(paths[i]) for i in b])).cpu() for b in np.array_split(np.arange(n),16)]).numpy()
        clf=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000))
        clf.fit(x[tr],F[tr,1])
        v=clf.decision_function(x[va])
        f,t,th=roc_curve(F[va,1],v,drop_intermediate=False)
        cut=float(th[1:][np.argmax((t-f)[1:].round(10))])
        s=clf.decision_function(x[te])
        y=F[te,1]
        res=dict(strip_width=width if name=='background' else None,validation_auc=[float(roc_auc_score(F[va,1],v))],threshold=cut,auc=float(roc_auc_score(y,s)),ap=float(ap(y,s)),cm=confusion_matrix(y,s>=cut).tolist(),scores={paths[i]:float(j) for i,j in zip(te,s)})
        save(name+'.json',res)
        print(name,res['auc'],res['cm'])
if 'control' in sys.argv:control()
