import numpy as np, json, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import corrupt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
d=np.load('neu.npz'); X,y,names=d['X'],d['y'],d['names']
cls=['Crazing','Inclusion','Patches','Pitted surface','Rolled-in scale','Scratches']
ex=[list(names).index(n) for n in ['crazing_1.jpg','inclusion_2.jpg','patches_1.jpg','pitted_surface_1.jpg','rolled-in_scale_1.jpg','scratches_1.jpg']]
# A: classes
fig,ax=plt.subplots(1,6,figsize=(12,2.4))
for a,i,c in zip(ax,ex,cls): a.imshow(X[i],cmap='gray',vmin=0,vmax=255); a.set_title(c,fontsize=12); a.axis('off')
plt.tight_layout(); plt.savefig('figs/fig_classes.png',dpi=200,bbox_inches='tight'); plt.close()
# B: corruptions (severity 2) on one image
i=list(names).index('inclusion_2.jpg'); xu=torch.from_numpy(X[i:i+1])
sets=[('clean',0,'Clean'),('brightness',0.5,'Darker (gain 0.5)'),('contrast',0.4,'Low contrast (0.4)'),('gauss_noise',0.08,'Noise (σ=0.08)'),('gauss_blur',2.0,'Blur (σ=2 px)')]
fig,ax=plt.subplots(1,5,figsize=(10,2.4))
for a,(k,l,t) in zip(ax,sets): a.imshow(corrupt(xu,k,l,seed=7)[0,0],cmap='gray',vmin=0,vmax=1); a.set_title(t,fontsize=11); a.axis('off')
plt.tight_layout(); plt.savefig('figs/fig_corruptions.png',dpi=200,bbox_inches='tight'); plt.close()
# C: near-duplicate pairs
pairs=[('scratches_14.jpg','scratches_15.jpg'),('pitted_surface_19.jpg','pitted_surface_27.jpg'),('scratches_176.jpg','scratches_262.jpg')]
pr=np.load('dup_pairs_hp.npy'); lut={(int(a),int(b)):v for a,b,v in pr}
fig,ax=plt.subplots(2,3,figsize=(6.6,4.6))
for c,(p,q) in enumerate(pairs):
    a,b=list(names).index(p),list(names).index(q); v=lut.get((min(a,b),max(a,b)))
    ax[0,c].imshow(X[a],cmap='gray'); ax[1,c].imshow(X[b],cmap='gray')
    ax[0,c].set_title(p.replace('.jpg',''),fontsize=9); ax[1,c].set_title(q.replace('.jpg','')+f'\nNCC={v:.2f}',fontsize=9)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig('figs/fig_dups.png',dpi=200,bbox_inches='tight'); plt.close()
