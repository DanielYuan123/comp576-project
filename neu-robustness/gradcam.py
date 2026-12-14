# Grad-CAM (Selvaraju et al. 2017) on ResNet-18 layer4 for clean vs corrupted test images
import torch, numpy as np, json, torch.nn.functional as F
from common import *
def load(tag):
    m,res=make_model('resnet18'); sd=torch.load(f'runs/{tag}.pt'); m.load_state_dict({k:v.float() for k,v in sd.items()}); m.eval(); return m,res
def cam(m, x01, res, cls=None):
    feats={}
    h=m.layer4.register_forward_hook(lambda mod,i,o: feats.__setitem__('a',o))
    x=to_input_f(x01,res).requires_grad_(False)
    out=m(x); h.remove()
    a=feats['a']; p=out.softmax(1)
    c=out.argmax(1) if cls is None else cls
    g=torch.autograd.grad(out.gather(1,c.view(-1,1)).sum(),a)[0]
    w=g.mean(dim=(2,3),keepdim=True); cm=F.relu((w*a).sum(1,keepdim=True))
    cm=F.interpolate(cm,size=x01.shape[-2:],mode='bilinear',align_corners=False)[:,0]
    cm=cm/(cm.flatten(1).max(1)[0].view(-1,1,1)+1e-8)
    return cm.detach(), c, p.detach()
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    C=['Cr','In','Pa','PS','RS','Sc']; CN=['crazing','inclusion','patches','pitted','rolled-in','scratches']
    X,y=load_data(); sp=json.load(open('splits.json'))['group']; te=np.array(sp['test'])
    g,res=load('group_resnet18_geo_b100_s0'); ra,_=load('group_resnet18_geo_randaug_b100_s0')
    rg=json.load(open('runs/group_resnet18_geo_b100_s0.json')); rr=json.load(open('runs/group_resnet18_geo_randaug_b100_s0.json'))
    # cases: blur-3 failures of G (Cr, RS, Pa) and noise-0.12 failures (In)
    cases=[]
    for key,kind,lvl,want in [('gauss_blur@3.0','gauss_blur',3.0,[4,2]),('gauss_noise@0.12','gauss_noise',0.12,[1])]:
        pg=np.array(rg['preds'][key]); pr=np.array(rr['preds'][key]); yt=y[te]
        for c in want:
            idx=[i for i in range(len(te)) if yt[i]==c and pg[i]!=c and pr[i]==c] or [i for i in range(len(te)) if yt[i]==c and pg[i]!=c]
            cases.append((idx[0],kind,lvl,key))
    fig,ax=plt.subplots(len(cases),4,figsize=(10.4,2.85*len(cases)))
    si={'gauss_blur':1+3*3+2,'gauss_noise':1+2*3+2}  # seed index used in eval_suite for severity-3 sets
    for r,(i,kind,lvl,key) in enumerate(cases):
        xall=corrupt(torch.from_numpy(X[te]),kind,lvl,seed=1000+si[kind]); xc=xall[i:i+1]; xcl=corrupt(torch.from_numpy(X[te[i]][None]),'clean',0)
        cm1,c1,p1=cam(g,xcl,res); cm2,c2,p2=cam(g,xc,res); cm3,c3,p3=cam(ra,xc,res)
        assert int(c2)==rg['preds'][key][i] and int(c3)==rr['preds'][key][i]
        lab=lambda c,p: f'pred: {CN[int(c)]} ({float(p[0,int(c)]):.2f})'
        ax[r,0].imshow(xcl[0,0],cmap='gray',vmin=0,vmax=1); ax[r,0].set_title(f'True: {CN[y[te[i]]]}\n({"blur σ=3" if kind=="gauss_blur" else "noise σ=0.12"} applied →)',fontsize=11)
        for j,(img,cmx,c,p,t) in enumerate([(xcl,cm1,c1,p1,'G model, clean'),(xc,cm2,c2,p2,'G model, corrupted'),(xc,cm3,c3,p3,'G+RandAug, corrupted')]):
            a=ax[r,j+1]; a.imshow(img[0,0],cmap='gray',vmin=0,vmax=1); a.imshow(cmx[0],cmap='jet',alpha=0.4,vmin=0,vmax=1)
            ok=int(c)==y[te[i]]; a.set_title(f'{t}\n{lab(c,p)}',fontsize=10.5,color='#008a17' if ok else '#c62828')
    for a in ax.ravel(): a.axis('off')
    plt.tight_layout(); plt.savefig('figs/fig_gradcam.png',dpi=200,bbox_inches='tight')
    print([ (int(te[i]),k) for i,_,_,k in cases])
