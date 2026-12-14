import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from aggregate import R
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#444444','ytick.color':'#444444'})
CAT=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
AUGS=['none','geo','geo_photo','geo_mixup','geo_cutmix','geo_randaug','geo_augmix']
AUGN={'none':'No aug.','geo':'Geometric (G)','geo_photo':'G + bright/contrast','geo_mixup':'G + Mixup','geo_cutmix':'G + CutMix','geo_randaug':'G + RandAugment','geo_augmix':'G + AugMix'}
def vals(k,f): return np.array([r['summary'][f] for r in R[k]])
# ---- Fig A: heatmap aug x condition at 100% labels
cols=[('clean_f1','Clean'),('brightness_f1','Darker*'),('contrast_f1','Low\ncontrast*'),('gauss_noise_f1','Gaussian\nnoise†'),('gauss_blur_f1','Gaussian\nblur†'),('mean_corr_f1','Mean of 12\ndegraded sets')]
for b in [100,20]:
    M=np.array([[vals(('group','resnet18',a,b),f).mean() for f,_ in cols] for a in AUGS]); S=np.array([[vals(('group','resnet18',a,b),f).std(ddof=1) if len(R[('group','resnet18',a,b)])>1 else np.nan for f,_ in cols] for a in AUGS])
    n=min(len(R[('group','resnet18',a,b)]) for a in AUGS)
    fig,ax=plt.subplots(figsize=(9.2,4.6))
    from matplotlib.colors import LinearSegmentedColormap
    cm=LinearSegmentedColormap.from_list('b',['#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
    ax.imshow(M,cmap=cm,vmin=0.3,vmax=1.0,aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            t=f'{M[i,j]:.2f}'+(f'\n±{S[i,j]:.2f}' if n>1 else '')
            ax.text(j,i,t,ha='center',va='center',fontsize=13 if n>1 else 14,color='white' if M[i,j]>0.68 else '#191919',fontweight='bold' if (j>0 and M[i,j]==M[:,j].max()) else 'normal')
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c for _,c in cols],fontsize=13); ax.set_yticks(range(len(AUGS))); ax.set_yticklabels([AUGN[a] for a in AUGS])
    ax.axvline(0.5,color='white',lw=4); ax.axvline(4.5,color='white',lw=4)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    plt.tight_layout(); plt.savefig(f'figs/fig_heatmap_b{b}.png',dpi=220,bbox_inches='tight'); plt.close()
    print('heatmap',b,'seeds n=',n)
# ---- Fig B: label budget, mean corrupted F1 grouped bars (budgets = ordinal blue)
fig,ax=plt.subplots(figsize=(9.2,4.0)); W=0.26; shades={20:'#84b9f3',50:'#338ced',100:'#1757ac'}
for bi,b in enumerate([20,50,100]):
    for ai,a in enumerate(AUGS):
        v=vals(('group','resnet18',a,b),'mean_corr_f1')
        if len(v)==0: continue
        x=ai+(bi-1)*W
        ax.bar(x,v.mean(),W*0.92,color=shades[b],label=f'{b}% labels' if ai==0 else None)
        if len(v)>1: ax.errorbar(x,v.mean(),yerr=v.std(ddof=1),color='#191919',capsize=2,lw=1)
        ax.scatter([x]*len(v),v,s=9,color='#191919',zorder=3)
ax.set_xticks(range(len(AUGS))); ax.set_xticklabels([AUGN[a].replace(' + ','+\n') for a in AUGS],fontsize=12.5)
ax.set_ylabel('Mean degraded macro-F1'); ax.set_ylim(0.4,0.9); ax.grid(axis='y',color='#e5e5e5'); ax.set_axisbelow(True)
ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=13)
plt.tight_layout(); plt.savefig('figs/fig_budget.png',dpi=220,bbox_inches='tight'); plt.close()
