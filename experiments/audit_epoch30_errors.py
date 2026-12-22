"""Read-only model/data audit; writes derived evidence only to outputs/analysis/."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["TORCH_HOME"] = str(ROOT / "model-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import prototype as p

RUN = ROOT / "outputs/experiments/epochs_5_10_30_fixed_lr_20261025"
OUT = ROOT / "outputs/analysis/epoch30_error_audit_20261025"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protected = [ROOT / "config.json", ROOT / "prototype.py", ROOT / "outputs/local_pilot_split.json",
             ROOT / "outputs/weights.pt"]
protected += [RUN / f"checkpoints/epoch_{e:03}/weights.pt" for e in (5, 10, 30)]
before = {str(q): digest(q) for q in protected}
cfg = p.load_config(ROOT / "config.json")
samples = p.load_samples(cfg)["test"]
by_path = {str(s.image): s for s in samples}
tables = {e: {r["image_path"]: r for r in read_csv(RUN / f"checkpoints/epoch_{e:03}/test_results.csv")}
          for e in (5, 10, 30)}
thresholds = {e: json.loads((RUN / f"checkpoints/epoch_{e:03}/training.json").read_text())["threshold"]
              for e in (5, 10, 30)}
assert all(set(t) == set(by_path) for t in tables.values())

rows = []
for path, s in by_path.items():
    r = {"image_path": path, "object_id": s.object_id, "anomaly_class": s.anomaly_class,
         "true_label": s.label, "mask_path": str(s.mask) if s.mask else ""}
    for e in (5, 10, 30):
        score = float(tables[e][path]["score"])
        r.update({f"score_{e}": score, f"pred_{e}": int(score >= thresholds[e]),
                  f"margin_{e}": score - thresholds[e]})
    r["error30"] = "FN" if s.label and not r["pred_30"] else "FP" if not s.label and r["pred_30"] else "correct"
    if s.mask:
        with Image.open(s.mask) as im:
            mask = np.asarray(im.convert("L")) > 0
            small = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
            areas_extra = {f"mask_pixels_{size}": int(np.count_nonzero(np.asarray(im.convert("L").resize((size,size), Image.Resampling.NEAREST)))) for size in (384,512)}
        yy, xx = np.where(mask)
        r.update(mask_pixels=int(mask.sum()), mask_pixels_256=int(small.sum()),
                 mask_bbox=[int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1],
                 mask_bbox_width=int(xx.max() - xx.min() + 1), mask_bbox_height=int(yy.max() - yy.min() + 1),
                 image_width=mask.shape[1], image_height=mask.shape[0])
        r.update(areas_extra)
    rows.append(r)

errors = [r for r in rows if r["error30"] != "correct"]
fn = [r for r in errors if r["error30"] == "FN"]
fp = [r for r in errors if r["error30"] == "FP"]
assert len(fn) == 5 and len(fp) == 3
zw_tp = sorted([r for r in rows if r["anomaly_class"] == "ZW" and r["error30"] == "correct"], key=lambda r: r["mask_pixels_256"])
controls = [zw_tp[0], zw_tp[len(zw_tp)//2], zw_tp[-1]]
targets = errors + controls
maps = {e: {} for e in (10, 30)}
verification = []
for e in (10, 30):
    ecfg = {**cfg, "checkpoint": str(RUN / f"checkpoints/epoch_{e:03}/weights.pt")}
    model = p.new_model(ecfg, checkpoint=True).eval()
    for r in targets:
        with Image.open(r["image_path"]) as im:
            score, heat, _, _ = p.infer(model, im.convert("RGB"), ecfg)
        diff = abs(score - r[f"score_{e}"])
        assert diff < 1e-5, (e, r["object_id"], diff)
        key = r["object_id"].replace("/", "_")
        maps[e][r["image_path"]] = heat
        np.save(OUT / f"{key}_heatmap_epoch{e}.npy", heat)
        r[f"heatmap_max_{e}"] = float(heat.max())
        with Image.open(r["image_path"]) as original:
            rgb_small = np.asarray(original.convert("RGB").resize((256,256),Image.Resampling.BILINEAR))
        components, count = ndimage.label(rgb_small.mean(axis=2) > 40)
        assert count > 0
        sizes = np.bincount(components.ravel()); sizes[0]=0
        cap = ndimage.binary_fill_holes(components == sizes.argmax())
        cap_margin = ndimage.binary_dilation(cap,iterations=5)
        peak_y,peak_x = np.unravel_index(heat.argmax(),heat.shape)
        r[f"heatmap_peak_xy_{e}"] = [int(peak_x),int(peak_y)]
        r[f"heatmap_peak_inside_cap_margin_{e}"] = bool(cap_margin[peak_y,peak_x])
        s = by_path[r["image_path"]]
        if s.mask:
            with Image.open(s.mask) as im:
                mask = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
            r[f"heatmap_mask_mean_{e}"] = float(heat[mask].mean())
            r[f"heatmap_outside_mean_{e}"] = float(heat[~mask].mean())
            r[f"heatmap_peak_in_mask_{e}"] = bool(mask[np.unravel_index(heat.argmax(), heat.shape)])
            ring = ndimage.binary_dilation(mask,iterations=10) & ~ndimage.binary_dilation(mask,iterations=3) & cap
            r[f"heatmap_nearby_ring_mean_{e}"] = float(heat[ring].mean())
            r[f"heatmap_cap_mean_{e}"] = float(heat[cap].mean())
        verification.append({"object_id": r["object_id"], "epoch": e, "score_difference": diff})
    del model
    torch.cuda.empty_cache()
print("Inference verified for 11 images x 2 checkpoints", flush=True)

def picture(r):
    with Image.open(r["image_path"]) as im:
        return np.asarray(im.convert("RGB"))

def mask_full(r):
    with Image.open(r["mask_path"]) as im:
        return np.asarray(im.convert("L")) > 0

def defect_panel(group, filename, title):
    fig, axes = plt.subplots(len(group), 5, figsize=(15, 3.0 * len(group)), squeeze=False)
    for i, r in enumerate(group):
        arr = picture(r); mask = mask_full(r)
        x0,y0,x1,y1 = r["mask_bbox"]
        cx, cy = (x0+x1)/2, (y0+y1)/2
        side = max(120, x1-x0+60, y1-y0+60)
        bx0=max(0,int(cx-side/2)); by0=max(0,int(cy-side/2))
        bx1=min(arr.shape[1],bx0+int(side)); by1=min(arr.shape[0],by0+int(side))
        axes[i,0].imshow(arr)
        axes[i,0].contour(mask, levels=[.5], colors=["#f0ae37"], linewidths=.8)
        axes[i,0].add_patch(Rectangle((bx0,by0), bx1-bx0, by1-by0, fill=False, edgecolor="#287dac", lw=1))
        axes[i,0].set_title(f'{r["object_id"]} | {r["error30"]}\n256 maskesi: {r["mask_pixels_256"]} piksel')
        axes[i,1].imshow(arr[by0:by1,bx0:bx1])
        axes[i,1].contour(mask[by0:by1,bx0:bx1], levels=[.5], colors=["#f0ae37"], linewidths=.8)
        axes[i,1].set_title("Özgün görüntüden kusur bölgesi")
        small = np.asarray(Image.fromarray(arr).resize((256,256),Image.Resampling.BILINEAR))
        a,b,c,d = bx0//4,by0//4,max(bx0//4+1,(bx1+3)//4),max(by0//4+1,(by1+3)//4)
        axes[i,2].imshow(small[b:d,a:c], interpolation="nearest")
        axes[i,2].set_title("256 girdisindeki aynı bölge\nGörmek için büyütülmüş")
        for j,e in enumerate((10,30),start=3):
            axes[i,j].imshow(arr)
            heat = maps[e][r["image_path"]]
            im = axes[i,j].imshow(heat,extent=(0,arr.shape[1],arr.shape[0],0),cmap="magma",vmin=0,vmax=1,alpha=.68)
            axes[i,j].contour(mask, levels=[.5], colors=["#61d6e8"], linewidths=.8)
            axes[i,j].set_title(f'{e} epoch: skor {r[f"score_{e}"]:.4f}\nEşik {thresholds[e]:.4f}; harita maks. {heat.max():.3f}')
        for ax in axes[i]: ax.axis("off")
    fig.suptitle(title+"\nSarı/mavi kontur: verilen kusur maskesi; ısı haritaları aynı mutlak 0–1 ölçeğinde",fontsize=13,y=.998)
    fig.subplots_adjust(top=1-1.2/(3*len(group)),bottom=.045,left=.015,right=.95,wspace=.04,hspace=.27)
    cbax=fig.add_axes([.968,.12,.012,.68]); fig.colorbar(im,cax=cbax,label="Piksel anomali puanı (0–1)")
    fig.savefig(OUT / filename, dpi=140,bbox_inches="tight"); plt.close(fig)

defect_panel(fn,"false_negatives.png","30 epoch: kaçırılan beş kusur (önceden incelenmiş pilot küme)")
defect_panel(controls,"zw_controls.png","ZW karşılaştırması: doğru yakalanmış küçük, orta ve büyük maskeli üç örnek")
fig,axes=plt.subplots(3,3,figsize=(11,11))
for i,r in enumerate(fp):
    arr=picture(r); axes[i,0].imshow(arr); axes[i,0].set_title(r["object_id"]+" | veri etiketi: normal")
    for j,e in enumerate((10,30),start=1):
        axes[i,j].imshow(arr)
        heat=maps[e][r["image_path"]]
        im=axes[i,j].imshow(heat,extent=(0,arr.shape[1],arr.shape[0],0),cmap="magma",vmin=0,vmax=1,alpha=.68)
        axes[i,j].set_title(f'{e} epoch: skor {r[f"score_{e}"]:.4f}\nEşik {thresholds[e]:.4f}; harita maks. {heat.max():.3f}')
    for ax in axes[i]: ax.axis("off")
fig.suptitle("30 epoch: üç yanlış alarm | tüm haritalarda ortak mutlak ölçek",fontsize=13)
fig.subplots_adjust(top=.90,left=.02,right=.93,bottom=.03,wspace=.03,hspace=.22)
cbax=fig.add_axes([.945,.13,.016,.65]);fig.colorbar(im,cax=cbax,label="Piksel anomali puanı (0–1)")
fig.savefig(OUT / "false_positives.png",dpi=145,bbox_inches="tight");plt.close(fig)

class_summary=[]
for name in ("OK","AK","HS","QS","ZW"):
    cohort=[r for r in rows if r["anomaly_class"]==name]
    for e in (5,10,30):
        missed=sum(r[f"pred_{e}"]!=r["true_label"] for r in cohort)
        class_summary.append({"anomaly_class":name,"epoch":e,"images":len(cohort),"errors":missed,
                              "correct_rate":1-missed/len(cohort)})
def quant(values):
    return {"n":len(values),"min":int(min(values)),"median":float(np.median(values)),"max":int(max(values))}
mask_summary={"all_anomalous":quant([r["mask_pixels_256"] for r in rows if r["true_label"]]),
              "ZW_missed":quant([r["mask_pixels_256"] for r in fn]),
              "ZW_caught":quant([r["mask_pixels_256"] for r in zw_tp])}

fig,axes=plt.subplots(1,2,figsize=(13,5.1),layout="constrained")
for name,col,marker in (("AK","#287dac","o"),("HS","#848a90","s"),("QS","#d7a448","D"),("ZW","#a55b88","^")):
    cohort=[r for r in rows if r["anomaly_class"]==name]
    axes[0].scatter([r["mask_pixels_256"] for r in cohort],[r["score_30"] for r in cohort],
                    label=f"{name} (n={len(cohort)})",c=col,marker=marker,alpha=.7,s=26)
axes[0].scatter([r["mask_pixels_256"] for r in fn],[r["score_30"] for r in fn],facecolors="none",edgecolors="#222",s=120,label="Kaçırılan kusur")
axes[0].axhline(thresholds[30],color="#222",ls="--",label=f"Görüntü eşiği {thresholds[30]:.4f}")
axes[0].set(xscale="log",xlabel="256×256 maskede kusurlu piksel sayısı (log ölçek)",ylabel="30 epoch görüntü anomali puanı",ylim=(-.03,1.03),title="264 kusurlu görüntü: maskenin alanı ve karar")
axes[0].legend(frameon=False,fontsize=8);axes[0].grid(alpha=.15)
x=np.arange(5);w=.24
for e,col,shift,hatch in ((5,"#c5c9cc",-w,"//"),(10,"#8bafc2",0,""),(30,"#287dac",w,"")):
    vals=[next(r["errors"] for r in class_summary if r["anomaly_class"]==n and r["epoch"]==e) for n in ("OK","AK","HS","QS","ZW")]
    bars=axes[1].bar(x+shift,vals,width=w,color=col,label=f"{e} epoch",hatch=hatch)
    axes[1].bar_label(bars,padding=2,fontsize=9)
axes[1].set(xticks=x,xticklabels=["OK\nn=98","AK\nn=65","HS\nn=125","QS\nn=1","ZW\nn=73"],ylabel="Hatalı karar sayısı",ylim=(0,145),title="Her sınıfta kaç yanlış karar var?")
axes[1].legend(frameon=False);axes[1].grid(axis="y",alpha=.15)
fig.savefig(OUT / "error_summary.png",dpi=160);plt.close(fig)

for filename,data in (("all_images.csv",rows),("error_details.csv",errors),("class_summary.csv",class_summary)):
    keys=list(dict.fromkeys(k for r in data for k in r))
    with (OUT/filename).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(data)
summary={"kind":"exploratory_error_audit","thresholds":thresholds,"class_summary":class_summary,
         "mask_summary_256":mask_summary,"errors":errors,"controls":controls,
         "reload_score_checks":verification,"protected_inputs_unchanged":all(digest(q)==before[str(q)] for q in protected),
         "scope":"Previously inspected local pilot; no training, threshold change or model selection performed",
         "diagnostic_cap_roi":"largest 8-bit grayscale>40 connected component, holes filled; 5-pixel dilation at 256 for peak location audit only; not used by the model",
         "source_files":[str(RUN/f"checkpoints/epoch_{e:03}/test_results.csv") for e in (5,10,30)]}
assert summary["protected_inputs_unchanged"]
(OUT/"audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"mask_summary":mask_summary,"errors":[{k:r[k] for k in ("object_id","error30","score_10","pred_10","score_30","pred_30")}|({"mask_pixels_256":r["mask_pixels_256"]} if r["true_label"] else {}) for r in errors],"class_summary":class_summary,"unchanged":summary["protected_inputs_unchanged"]},ensure_ascii=False,indent=2))
