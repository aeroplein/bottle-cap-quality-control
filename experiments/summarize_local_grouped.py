from pathlib import Path
import json,csv,statistics as st
O=Path('outputs/experiments/grouped_20261213')
def read(name):
    return json.loads((O/(name+'.json')).read_text())
r=read('split')
assert len(r)==189
for k in ('sha256','input_sha256','group','image_path'):
    assert len({x[k] for x in r})==len({(x[k],x['split']) for x in r})
assert len({x['mask_id'] for x in r if x['mask_id'] is not None})==66
test={x['image_path']:x['label'] for x in r if x['split']=='test'}
assert all(len({x['split'] for x in r if x['image_path'] in pair[:2]})==1 for pair in read('audit')['edges'])
def write(name,fields,data):
    with (O/name).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.writer(file)
        w.writerow(fields.split())
        w.writerows(data)
def mean(seq):
    return [round(st.mean(s),4) for s in zip(*seq)]
write('manifest.csv','image_path label split group mask_id sha256 input_sha256',[[x[k] for k in 'image_path label split group mask_id sha256 input_sha256'.split()] for x in r])
cls=[]
seg=[]
for m in ('frozen','background','resnet18','efficientnet_b0','mobilenet_v3_small'):
    runs=[]
    for seed in ([''] if m in ('frozen','background') else ['_42','_43','_44']):
        a=read(m+seed)
        assert set(a['scores'])==set(test)
        tn,fp,fn,tp=[i for row in a['cm'] for i in row]
        assert tn+fp==22 and tp+fn==14
        for lab in ['0','1']:
            assert sum(a['scores'][p]>=a['threshold'] for p in test if test[p]==lab)==[fp,tp][int(lab)]
        runs.append([max(a['validation_auc']),a['auc'],a['ap'],tp,tn,tp/14,tn/22,(tp/14+tn/22)/2])
        cls.append([m,seed.strip('_'),*runs[-1]])
    print(m,mean(runs))
    cls.append([m,'mean',*mean(runs)])
write('classification.csv','model seed val_auc test_auc test_ap tp tn recall specificity balanced_accuracy',cls)
for width in (384,640):
    for flip in (0,1):
        runs=[]
        for seed in (42,43,44):
            a=read(f'pixel_{width}_{flip}_{seed}')
            runs.append(a['validation']+a['test'])
            seg.append([width,flip,seed,*runs[-1]])
        print(width,flip,mean(runs))
        seg.append([width,flip,'mean',*mean(runs)])
write('localization.csv','width flip seed val_dent val_scratch val_stain val_macro test_dent test_scratch test_stain test_macro',seg)
