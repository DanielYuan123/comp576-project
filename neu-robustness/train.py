import argparse, json, time, os, numpy as np, torch, torch.nn.functional as F
from common import *; import augment
ap=argparse.ArgumentParser()
ap.add_argument('--arch',default='resnet18'); ap.add_argument('--aug',default='geo')
ap.add_argument('--budget',type=int,default=100); ap.add_argument('--split',default='group')
ap.add_argument('--seed',type=int,default=0); ap.add_argument('--out',default='runs')
ap.add_argument('--save',action='store_true'); ap.add_argument('--lr',type=float,default=5e-4)
a=ap.parse_args()
EPOCHS={100:12,50:20,20:35}[a.budget]
tag=f'{a.split}_{a.arch}_{a.aug}_b{a.budget}_s{a.seed}'
os.makedirs(a.out,exist_ok=True); outf=f'{a.out}/{tag}.json'
if os.path.exists(outf): print('skip',tag); raise SystemExit
torch.manual_seed(a.seed); np.random.seed(a.seed); g=torch.Generator().manual_seed(a.seed)
X,y=load_data(); sp=json.load(open('splits.json'))[a.split]
tr=np.array(sp['train' if a.budget==100 else f'train{a.budget}']); va=np.array(sp['val']); te=np.array(sp['test'])
model,res=make_model(a.arch); model=model.to(memory_format=torch.channels_last)
Xu=torch.from_numpy(X)
# training images pre-resized to model resolution (augmentations applied at that resolution)
Xtr=F.interpolate(Xu[tr].float().div(255).unsqueeze(1),size=(res,res),mode='bilinear',align_corners=False,antialias=True)
ytr=torch.from_numpy(y[tr]).long()
Xva=Xu[va].float().div(255).unsqueeze(1); yva=y[va]
bs=32; steps_per=int(np.ceil(len(tr)/bs)); total=EPOCHS*steps_per; warm=max(1,int(0.05*total))
opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.05)
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: (s+1)/warm if s<warm else 0.5*(1+np.cos(np.pi*(s-warm)/max(1,total-warm))))
best=(-1,None,-1,1e9); hist=[]; t0=time.time()
for ep in range(EPOCHS):
    model.train(); perm=torch.randperm(len(tr),generator=g); tl=0
    for i in range(steps_per):
        idx=perm[i*bs:(i+1)*bs]
        xb,yb=augment.apply(Xtr[idx],ytr[idx],a.aug,g)
        out=model(to_input_f(xb,res)); loss=torch.sum(-yb*F.log_softmax(out,1),1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl+=loss.item()
    lg=predict(model,Xva,res); p=lg.argmax(1).numpy(); vf=macro_f1(confusion(yva,p)); va_acc=float((p==yva).mean())
    vl=float(F.cross_entropy(lg,torch.from_numpy(yva).long()))
    hist.append(dict(epoch=ep+1,train_loss=tl/steps_per,val_f1=vf,val_acc=va_acc,val_loss=vl,time=time.time()-t0))
    # model selection on validation only: highest val macro-F1, ties broken by lower val loss
    if vf>best[0] or (vf==best[0] and vl<best[3]): best=(vf,{k:v.detach().clone() for k,v in model.state_dict().items()},ep+1,vl)
    print(f'{tag} ep{ep+1} loss {tl/steps_per:.3f} val_f1 {vf:.4f} val_loss {vl:.4f} t {time.time()-t0:.0f}s',flush=True)
train_time=time.time()-t0
model.load_state_dict(best[1])
summ,full,preds=eval_suite(model,Xu[te],y[te],res)
json.dump(dict(config=vars(a),tag=tag,epochs=EPOCHS,res=res,n_train=len(tr),best_epoch=best[2],best_val_f1=best[0],train_time_s=train_time,
               history=hist,summary=summ,full=full,preds=preds,test_idx=te.tolist()),open(outf,'w'))
if a.save: torch.save({k:v.half() for k,v in best[1].items()},f'{a.out}/{tag}.pt')
print('DONE',tag,json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in summ.items() if k!='per_class_recall'}),f'train {train_time:.0f}s',flush=True)
