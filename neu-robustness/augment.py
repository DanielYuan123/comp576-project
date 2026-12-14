import torch, math, numpy as np, torch.nn.functional as F
from torchvision.transforms import v2
def geometric(x, g):
    """x: B x 1 x H x W float [0,1]; random h/v flips + rotation in [-10,10] deg"""
    B=x.shape[0]
    fh=torch.rand(B,generator=g)<0.5; fv=torch.rand(B,generator=g)<0.5
    x=torch.where(fh.view(B,1,1,1),x.flip(-1),x); x=torch.where(fv.view(B,1,1,1),x.flip(-2),x)
    ang=(torch.rand(B,generator=g)*20-10)*math.pi/180
    c,s=torch.cos(ang),torch.sin(ang); z=torch.zeros(B)
    theta=torch.stack([torch.stack([c,-s,z],1),torch.stack([s,c,z],1)],1)
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    return F.grid_sample(x,grid,mode='bilinear',padding_mode='reflection',align_corners=False)
def photometric(x, g, b=0.3, c=0.3):
    B=x.shape[0]
    bf=1+(torch.rand(B,generator=g)*2-1)*b; cf=1+(torch.rand(B,generator=g)*2-1)*c
    x=x*bf.view(B,1,1,1); m=x.mean(dim=(2,3),keepdim=True); x=m+cf.view(B,1,1,1)*(x-m)
    return x.clamp(0,1)
_ra=v2.RandAugment(num_ops=2,magnitude=9); _am=v2.AugMix(severity=3,mixture_width=3,all_ops=False); _ta=v2.TrivialAugmentWide()
def policy(x, which):
    xu=(x*255).round().to(torch.uint8); op={'randaug':_ra,'augmix':_am,'trivial':_ta}[which]
    return torch.stack([op(xi) for xi in xu]).float().div(255)
def mix(x, y1h, g, kind, alpha):
    B=x.shape[0]; lam=float(np.random.default_rng(int(torch.randint(0,2**31,(1,),generator=g))).beta(alpha,alpha))
    perm=torch.randperm(B,generator=g)
    if kind=='mixup':
        return lam*x+(1-lam)*x[perm], lam*y1h+(1-lam)*y1h[perm]
    H,W=x.shape[-2:]; rh=int(H*math.sqrt(1-lam)); rw=int(W*math.sqrt(1-lam))
    cy=int(torch.randint(0,H,(1,),generator=g)); cx=int(torch.randint(0,W,(1,),generator=g))
    y0,y1=max(cy-rh//2,0),min(cy+rh//2,H); x0,x1=max(cx-rw//2,0),min(cx+rw//2,W)
    x=x.clone(); x[:,:,y0:y1,x0:x1]=x[perm][:,:,y0:y1,x0:x1]
    lam=1-(y1-y0)*(x1-x0)/(H*W)
    return x, lam*y1h+(1-lam)*y1h[perm]
def apply(x, y, aug, g):
    """x: B x1xHxW [0,1]; returns x, soft targets"""
    y1h=F.one_hot(y,6).float()
    if aug=='none': return x,y1h
    x=geometric(x,g)
    if aug=='geo': return x,y1h
    if aug=='geo_photo': return photometric(x,g),y1h
    if aug=='geo_mixup': return mix(x,y1h,g,'mixup',0.2)
    if aug=='geo_cutmix': return mix(x,y1h,g,'cutmix',1.0)
    if aug in ('geo_randaug','geo_augmix','geo_trivial'): return policy(x,aug[4:]),y1h
    raise ValueError(aug)
