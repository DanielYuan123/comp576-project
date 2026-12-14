import numpy as np, torch, torch.nn.functional as F, timm, json, os
torch.set_num_threads(2)
WDIR='/home/claude/weights'
ARCH={ # timm name, local ImageNet-1k weight file, input res
 'resnet18':('resnet18','resnet18_a1_0-d63eafa0.pth',160),
 'resnet50':('resnet50','resnet50_a1_0-14fe96d1.pth',160),
 'efficientnet_b0':('efficientnet_b0','efficientnet_b0_ra-3dd342df.pth',160),
 'mobilenetv3_large':('mobilenetv3_large_100','mobilenetv3_large_100_ra-f55367f5.pth',160),
 'tinyvit_5m':('tiny_vit_5m_224','tiny_vit_5m_22kto1k_distill.pth',224),
 'resnet18_scratch':('resnet18',None,160),
}
MEAN=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1); STD=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
def make_model(arch):
    name,w,res=ARCH[arch]
    if w is None: return timm.create_model(name,pretrained=False,num_classes=6),res
    if arch=='tinyvit_5m':  # original Microsoft checkpoint -> timm key names (1:1 positional, shape-checked)
        m=timm.create_model(name,pretrained=False,num_classes=6); t=m.state_dict()
        s=torch.load(os.path.join(WDIR,w),map_location='cpu')['model']
        ks=[k for k in s if not k.endswith('attention_bias_idxs')]; kt=list(t.keys()); assert len(ks)==len(kt)
        new={}
        for a,b in zip(ks,kt):
            if b.startswith('head.fc'): new[b]=t[b]; continue
            assert s[a].shape==t[b].shape,(a,b); new[b]=s[a]
        m.load_state_dict(new); return m,res
    m=timm.create_model(name,pretrained=True,num_classes=6,pretrained_cfg_overlay=dict(file=os.path.join(WDIR,w)))
    return m,res
def load_data():
    d=np.load('/home/claude/proj/neu.npz'); return d['X'],d['y']
def to_input(xu8, res):
    """xu8: uint8 tensor N x H x W (grayscale) -> normalized N x 3 x res x res float"""
    x=xu8.float().div(255).unsqueeze(1)
    if x.shape[-1]!=res: x=F.interpolate(x,size=(res,res),mode='bilinear',align_corners=False,antialias=True)
    return ((x.repeat(1,3,1,1)-MEAN)/STD).contiguous(memory_format=torch.channels_last)
def to_input_f(x01, res):
    """x01: float N x 1 x h x w in [0,1]"""
    if x01.shape[-1]!=res: x01=F.interpolate(x01,size=(res,res),mode='bilinear',align_corners=False,antialias=True)
    return ((x01.repeat(1,3,1,1)-MEAN)/STD).contiguous(memory_format=torch.channels_last)
# ---------------- deterministic test-time corruptions (applied at native 200x200, [0,1]) -------------
CORR={'brightness':[0.7,0.5,0.3],      # illumination gain (darker)
      'contrast':[0.6,0.4,0.25],       # contrast factor around image mean
      'gauss_noise':[0.04,0.08,0.12],  # noise std
      'gauss_blur':[1.0,2.0,3.0]}      # blur sigma (px at 200x200)
def gaussian_blur(x, sigma):
    k=int(2*round(3*sigma)+1); t=torch.arange(k)-k//2; g=torch.exp(-t.float()**2/(2*sigma**2)); g=g/g.sum()
    x=F.pad(x,(k//2,k//2,k//2,k//2),mode='reflect')
    x=F.conv2d(x,g.view(1,1,1,k)); return F.conv2d(x,g.view(1,1,k,1))
def corrupt(xu8, kind, level, seed=0):
    x=xu8.float().div(255).unsqueeze(1)
    if kind=='clean': pass
    elif kind=='brightness': x=x*level
    elif kind=='contrast': m=x.mean(dim=(2,3),keepdim=True); x=m+level*(x-m)
    elif kind=='gauss_noise':
        g=torch.Generator().manual_seed(seed); x=x+level*torch.randn(x.shape,generator=g)
    elif kind=='gauss_blur': x=gaussian_blur(x,level)
    x=(x.clamp(0,1)*255).round().div(255)   # re-quantize like a real 8-bit sensor
    return x
def macro_f1(cm):
    tp=np.diag(cm); p=tp/np.maximum(cm.sum(0),1); r=tp/np.maximum(cm.sum(1),1)
    f=np.where(p+r>0,2*p*r/np.maximum(p+r,1e-12),0); return float(f.mean())
def confusion(y,p,k=6):
    cm=np.zeros((k,k),int)
    for a,b in zip(y,p): cm[a,b]+=1
    return cm
@torch.no_grad()
def predict(model, x01, res, bs=128):
    model.eval(); out=[]
    for i in range(0,len(x01),bs): out.append(model(to_input_f(x01[i:i+bs],res)).float())
    return torch.cat(out)
def eval_suite(model, Xte_u8, yte, res):
    res_d={}; preds={}
    sets=[('clean',0)]+[(k,l) for k,v in CORR.items() for l in v]
    for si,(k,l) in enumerate(sets):
        x=corrupt(Xte_u8,k,l,seed=1000+si)
        logits=predict(model,x,res); p=logits.argmax(1).numpy()
        cm=confusion(yte,p); key=k if k=='clean' else f'{k}@{l}'
        res_d[key]=dict(acc=float((p==yte).mean()),f1=macro_f1(cm),cm=cm.tolist())
        preds[key]=p.tolist()
    cf=[v['f1'] for k,v in res_d.items() if k!='clean']; ca=[v['acc'] for k,v in res_d.items() if k!='clean']
    summ=dict(clean_acc=res_d['clean']['acc'],clean_f1=res_d['clean']['f1'],mean_corr_f1=float(np.mean(cf)),mean_corr_acc=float(np.mean(ca)))
    for k in CORR: summ[f'{k}_f1']=float(np.mean([res_d[f'{k}@{l}']['f1'] for l in CORR[k]]))
    summ['f1_drop']=summ['clean_f1']-summ['mean_corr_f1']
    cm=np.array(res_d['clean']['cm']); summ['per_class_recall']=(np.diag(cm)/cm.sum(1)).tolist()
    return summ,res_d,preds
