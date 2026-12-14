import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
from aggregate import R
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666'})
BLUE,ORANGE='#257de0','#f47230'
cl=json.load(open('runs/classical_lbp_svm.json')) if os.path.exists('runs/classical_lbp_svm.json') else None
rows=[('resnet18_scratch','ResNet-18, scratch (11.2M)'),('mobilenetv3_large','MobileNetV3-L (4.2M)'),('efficientnet_b0','EfficientNet-B0 (4.0M)'),
      ('tinyvit_5m','TinyViT-5M (5.1M)'),('resnet50','ResNet-50 (23.5M)'),('resnet18','ResNet-18 (11.2M)')]
fig,axs=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
for ax,b in zip(axs,[20,100]):
    labels=[]; yy=0
    allrows=([('lbp','LBP + SVM (classical)')] if cl else [])+rows
    for arch,name in allrows:
        if arch=='lbp': c=cl[f'group_b{b}']['summary']['clean_f1']; m=cl[f'group_b{b}']['summary']['mean_corr_f1']
        else:
            rs=[r for r in R[('group',arch,'geo',b)] if r['config']['seed']==0]; assert len(rs)==1; c=np.mean([r['summary']['clean_f1'] for r in rs]); m=np.mean([r['summary']['mean_corr_f1'] for r in rs])
        ax.plot([m,c],[yy,yy],color='#bbbbbb',lw=2,zorder=1)
        ax.scatter(c,yy,s=80,color=BLUE,zorder=3,edgecolor='white',lw=1.5,label='Clean' if yy==0 else None)
        ax.scatter(m,yy,s=80,color=ORANGE,zorder=3,edgecolor='white',lw=1.5,label='Mean of 12 degraded sets' if yy==0 else None)
        ax.text(c+0.03,yy,f'{c:.2f}',va='center',fontsize=12.5,color='#191919'); ax.text(m-0.03,yy,f'{m:.2f}',va='center',ha='right',fontsize=12.5,color='#191919')
        labels.append(name); yy+=1
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels); ax.set_xlim(0.0,1.13); ax.set_title(f'{b}% of training labels (seed 0)',fontsize=15)
    ax.grid(axis='x',color='#e5e5e5'); ax.set_axisbelow(True); ax.set_xlabel('Test macro-F1')
fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,loc='upper center',ncol=2,fontsize=14,bbox_to_anchor=(0.6,1.07))
plt.tight_layout(); plt.savefig('figs/fig_arch.png',dpi=220,bbox_inches='tight'); plt.close()
# leakage
st=json.load(open('splits.json'))['stats']
C=['Crazing','Inclusion','Patches','Pitted','Rolled-in','Scratches']
fig,ax=plt.subplots(figsize=(6.4,3.6))
v=np.array(st['random_test_leak_per_class'])*100
ax.bar(range(6),v,0.9,color=ORANGE); 
for i,x in enumerate(v): ax.text(i,x+1.5,f'{x:.0f}%',ha='center',fontsize=11)
ax.axhline(st['random_test_leak']*100,color='#191919',lw=1.2,ls='--'); ax.text(-0.45,st['random_test_leak']*100+2.5,f"all classes: {st['random_test_leak']*100:.0f}%",ha='left',fontsize=10.5)
ax.set_xticks(range(6)); ax.set_xticklabels(C,fontsize=10.5); ax.set_ylim(0,105); ax.set_ylabel('% of test images with a\nnear-duplicate in training')
ax.set_title('Random 70/15/15 split (our group split: 0%)',fontsize=12)
ax.grid(axis='y',color='#e5e5e5'); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig('figs/fig_leak.png',dpi=220,bbox_inches='tight'); plt.close()
