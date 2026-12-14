import numpy as np, cv2, time, sys
d=np.load('neu.npz'); X,y=d['X'],d['y']
def dihedral(a,k):
    a=np.rot90(a,k%4); return np.ascontiguousarray(a[:,::-1] if k>=4 else a)
H=np.stack([a.astype(np.float32)-cv2.GaussianBlur(a.astype(np.float32),(0,0),3) for a in X])
P=64; offs=[(68,68),(10,10),(10,126),(126,10),(126,126)]
def ncc(i,j):
    best=-1
    for k in range(8):
        B=dihedral(H[j],k)
        for (r,c) in offs:
            p=H[i][r:r+P,c:c+P]
            best=max(best,float(cv2.matchTemplate(B,p,cv2.TM_CCOEFF_NORMED).max()))
    return best
if sys.argv[1]=='calib':
    rng=np.random.default_rng(0); t=time.time()
    rv=[ncc(*rng.choice(1800,2,replace=False)) for _ in range(300)]
    print('time/pair',(time.time()-t)/300)
    print('random NCC pct 50/99/max',np.percentile(rv,[50,99,100]).round(3))
    pr=np.load('dup_pairs.npy'); o=np.argsort(-pr[:,2])
    for idx in list(o[:5])+list(o[[500,1000,2000,3000,5000]]):
        a,b=int(pr[idx,0]),int(pr[idx,1]); print('old',pr[idx,2].round(3),'new',round(ncc(a,b),3), y[a],y[b])
else:
    pr=np.load('dup_pairs.npy'); t=time.time()
    out=np.array([(a,b,ncc(int(a),int(b))) for a,b in pr[:,:2]])
    np.save('dup_pairs_hp.npy',out); print('time',time.time()-t)
