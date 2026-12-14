# Classical baseline: multi-scale uniform LBP histograms + RBF-SVM (LBP family = basis of the original NEU benchmark method)
import numpy as np, json, time, torch
from skimage.feature import local_binary_pattern
from sklearn.svm import SVC; from sklearn.preprocessing import StandardScaler
from common import corrupt, CORR, confusion, macro_f1
d=np.load('neu.npz'); X,y=d['X'],d['y']; sp=json.load(open('splits.json'))
def feats(imgs):
    out=[]
    for a in imgs:
        h=[]
        for P,R in [(8,1),(16,2),(24,3)]:
            l=local_binary_pattern(a,P,R,method='uniform'); hh,_=np.histogram(l,bins=P+2,range=(0,P+2)); h.append(hh/hh.sum())
        out.append(np.concatenate(h))
    return np.array(out)
res={}
for split in ['group','random']:
  for budget in [100,20,50]:
    s=sp[split]; tr=np.array(s['train' if budget==100 else f'train{budget}']); va=np.array(s['val']); te=np.array(s['test'])
    t=time.time(); Ftr,Fva=feats(X[tr]),feats(X[va]); sc=StandardScaler().fit(Ftr)
    best=None
    for C in [1,10,100]:
        for gm in ['scale',0.01,0.1]:
            clf=SVC(C=C,gamma=gm).fit(sc.transform(Ftr),y[tr]); f=macro_f1(confusion(y[va],clf.predict(sc.transform(Fva))))
            if best is None or f>best[0]: best=(f,C,gm,clf)
    clf=best[3]; out={}
    sets=[('clean',0)]+[(k,l) for k,v in CORR.items() for l in v]
    for si,(k,l) in enumerate(sets):
        xc=(corrupt(torch.from_numpy(X[te]),k,l,seed=1000+si)[:,0]*255).round().byte().numpy()
        p=clf.predict(sc.transform(feats(xc))); key=k if k=='clean' else f'{k}@{l}'
        out[key]=dict(acc=float((p==y[te]).mean()),f1=macro_f1(confusion(y[te],p)))
    cf=[v['f1'] for k,v in out.items() if k!='clean']
    summ=dict(clean_acc=out['clean']['acc'],clean_f1=out['clean']['f1'],mean_corr_f1=float(np.mean(cf)))
    for k in CORR: summ[f'{k}_f1']=float(np.mean([out[f'{k}@{l}']['f1'] for l in CORR[k]]))
    res[f'{split}_b{budget}']=dict(summary=summ,full=out,C=best[1],gamma=str(best[2]),val_f1=best[0],time=time.time()-t)
    print(split,budget,{k:round(v,3) for k,v in summ.items()},flush=True)
json.dump(res,open('runs/classical_lbp_svm.json','w'))
