# Near-duplicate audit of NEU: CNN-embedding candidates (8 dihedral variants) + pixel NCC verification
import numpy as np, torch, timm, cv2, time, json
torch.set_num_threads(2)
d = np.load('neu.npz'); X, y = d['X'], d['y']; N = len(X)
def dihedral(a, k):  # k in 0..7
    a = np.rot90(a, k % 4)
    return np.ascontiguousarray(a[:, ::-1] if k >= 4 else a)
m = timm.create_model('resnet18', pretrained=False, num_classes=0)
sd = torch.load('/home/claude/weights/resnet18_a1_0-d63eafa0.pth', map_location='cpu'); sd = {k:v for k,v in sd.items() if not k.startswith('fc.')}
print(m.load_state_dict(sd, strict=False)); m.eval()
mean, std = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1), torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
def embed(imgs):
    out=[]
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            x = torch.from_numpy(np.stack(imgs[i:i+64])).float().div(255).unsqueeze(1).repeat(1,3,1,1)
            x = torch.nn.functional.interpolate(x, size=160, mode='bilinear', align_corners=False)
            out.append(m((x-mean)/std))
    f = torch.cat(out); return torch.nn.functional.normalize(f, dim=1).numpy()
t=time.time()
E = np.stack([embed([dihedral(a,k) for a in X]) for k in range(8)])  # 8 x N x D
print('embed time', time.time()-t)
S = np.max(np.einsum('nd,kmd->knm', E[0], E), axis=0)  # max over variants of B
np.fill_diagonal(S, -1)
K = 10
cand = np.argsort(-S, axis=1)[:, :K]
# pixel verification on 2x downsampled images
Xs = np.stack([cv2.resize(a, (100,100), interpolation=cv2.INTER_AREA) for a in X]).astype(np.float32)
P = 48; offs = [(26,26),(0,0),(0,52),(52,0),(52,52)]
def ncc(i, j):
    best = -1
    for k in range(8):
        B = dihedral(Xs[j], k)
        for (r,c) in offs:
            p = Xs[i][r:r+P, c:c+P]
            if p.std() < 1e-3: continue
            best = max(best, float(cv2.matchTemplate(B, p, cv2.TM_CCOEFF_NORMED).max()))
    return best
t=time.time()
pairs = {}
for i in range(N):
    for j in cand[i]:
        a,b = (i,int(j)) if i<j else (int(j),i)
        if (a,b) not in pairs: pairs[(a,b)] = ncc(a,b)
print('verify time', time.time()-t, 'pairs', len(pairs))
np.save('dup_pairs.npy', np.array([(a,b,v,S[a,b]) for (a,b),v in pairs.items()]))
