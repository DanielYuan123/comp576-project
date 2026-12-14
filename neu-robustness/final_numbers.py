# Prints every number quoted in the poster text, computed from runs/*.json (used for cross-checking the poster).
import json, numpy as np
from aggregate import R
def m(k,f): v=[r['summary'][f] for r in R[k]]; return np.mean(v), np.std(v,ddof=1) if len(v)>1 else 0, len(v)
AUGS=['none','geo','geo_photo','geo_mixup','geo_cutmix','geo_randaug','geo_augmix']
print('== ResNet-18 group split: mean degraded F1 (mean, sd, n) and clean F1')
for b in [100,50,20]:
    for a in AUGS:
        d=m(('group','resnet18',a,b),'mean_corr_f1'); c=m(('group','resnet18',a,b),'clean_f1')
        print(f'b{b:3} {a:12} degraded {d[0]:.3f}±{d[1]:.3f} n={d[2]}  clean {c[0]:.3f}  dark {m(("group","resnet18",a,b),"brightness_f1")[0]:.3f} contr {m(("group","resnet18",a,b),"contrast_f1")[0]:.3f} noise {m(("group","resnet18",a,b),"gauss_noise_f1")[0]:.3f} blur {m(("group","resnet18",a,b),"gauss_blur_f1")[0]:.3f}')
allclean=[r['summary']['clean_f1'] for k,rs in R.items() if k[0]=='group' and k[1]!='resnet18_scratch' for r in rs]
print('min clean F1 over all pretrained group runs:',min(allclean), 'n runs', len(allclean))
print('== random vs group (resnet18 geo seed0)')
for b in [100,20]:
    for sp in ['random','group']:
        r=[x for x in R[(sp,'resnet18','geo',b)] if x['config']['seed']==0][0]['summary']; print(sp,b,'clean',round(r['clean_f1'],3),'degraded',round(r['mean_corr_f1'],3))
print('== archs (geo, seed0)')
for arch in ['resnet18','resnet50','efficientnet_b0','mobilenetv3_large','tinyvit_5m','resnet18_scratch']:
    for b in [100,20]:
        r=[x for x in R[('group',arch,'geo',b)] if x['config']['seed']==0][0]['summary']; print(arch,b,'clean',round(r['clean_f1'],3),'degraded',round(r['mean_corr_f1'],3),'noise',round(r['gauss_noise_f1'],3))
import glob,os
if os.path.exists('runs/classical_lbp_svm.json'):
    c=json.load(open('runs/classical_lbp_svm.json'))
    for k,v in c.items(): print('LBP',k,{kk:round(vv,3) for kk,vv in v['summary'].items()})
# crazing recall under blur sigma 3
y=np.load('neu.npz')['y']
for a in ['geo','geo_randaug']:
    rec=[]
    for r in R[('group','resnet18',a,100)]:
        p=np.array(r['preds']['gauss_blur@3.0']); yt=y[r['test_idx']]; rec.append(((p==0)&(yt==0)).sum()/(yt==0).sum())
    print('crazing recall blur3',a,rec)
for a in ['geo','geo_randaug']:
    for key in ['gauss_blur@3.0','gauss_noise@0.12']:
        P=np.concatenate([r['preds'][key] for r in R[('group','resnet18',a,100)]]); print('share',a,key,np.round(np.bincount(P,minlength=6)/len(P),3))
n=len([1 for k,rs in R.items() for r in rs]); t=sum(r['train_time_s'] for rs in R.values() for r in rs)
print('total runs',n,'train hours',round(t/3600,2))
# per-epoch cost per augmentation (resnet18, 100% labels, median over epochs & seeds)
for a in AUGS:
    ts=[]
    for r in R[('group','resnet18',a,100)]:
        h=r['history']; ts+= [h[0]['time']]+[h[i]['time']-h[i-1]['time'] for i in range(1,len(h))]
    print('epoch s',a,round(float(np.median(ts)),1))
