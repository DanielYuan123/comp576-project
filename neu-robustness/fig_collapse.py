import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.spines.top':False,'axes.spines.right':False})
CAT=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17']
CN=['crazing','inclusion','patches','pitted','rolled-in','scratches']
def share(aug,key):
    fs=sorted(glob.glob(f'runs/group_resnet18_{aug}_b100_s*.json')); P=np.concatenate([json.load(open(f))['preds'][key] for f in fs]); return np.bincount(P,minlength=6)/len(P), len(fs)
rows=[('geo','clean','G · clean'),('geo','gauss_blur@3.0','G · blur σ=3'),('geo_randaug','gauss_blur@3.0','G+RandAug · blur σ=3'),
      ('geo','gauss_noise@0.12','G · noise σ=0.12'),('geo_randaug','gauss_noise@0.12','G+RandAug · noise σ=0.12')]
fig,ax=plt.subplots(figsize=(9.5,4.0))
for i,(a,k,name) in enumerate(rows[::-1]):
    s,n=share(a,k); left=0
    for c in range(6):
        ax.barh(i,s[c],left=left,color=CAT[c],edgecolor='white',lw=1.5,label=CN[c] if i==0 else None)
        if s[c]>=0.08: ax.text(left+s[c]/2,i,f'{s[c]*100:.0f}%',ha='center',va='center',fontsize=12,color='#191919')
        left+=s[c]
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows[::-1]]); ax.set_xlim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(['0','25%','50%','75%','100%'])
ax.set_xlabel(f'Share of predictions per class (true share 16.7% each; ResNet-18, 100% labels, {n} seeds pooled)',fontsize=12)
ax.legend(ncol=6,frameon=False,loc='upper center',bbox_to_anchor=(0.45,1.17),fontsize=13,handlelength=1)
plt.tight_layout(); plt.savefig('figs/fig_collapse.png',dpi=220,bbox_inches='tight')
