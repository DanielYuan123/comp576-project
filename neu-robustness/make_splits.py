import numpy as np, json
d=np.load('neu.npz'); y=d['y']; N=len(y)
pr=np.load('dup_pairs_hp.npy'); sel=pr[pr[:,2]>=0.9]
par=list(range(N))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for a,b,_ in sel: par[f(int(a))]=f(int(b))
g=np.array([f(i) for i in range(N)]); _,g=np.unique(g,return_inverse=True)
adj=[set() for _ in range(N)]
for a,b,_ in sel: adj[int(a)].add(int(b)); adj[int(b)].add(int(a))
def leak(test,train):  # fraction of test imgs sharing a dup group with any train img
    tr=set(g[train]); return np.mean([g[i] in tr for i in test])
rng=np.random.default_rng(576)
# random stratified split
rs={'train':[],'val':[],'test':[]}
for c in range(6):
    idx=rng.permutation(np.where(y==c)[0]); rs['test']+=list(idx[:45]); rs['val']+=list(idx[45:90]); rs['train']+=list(idx[90:])
# group-aware stratified split
gs={'train':[],'val':[],'test':[]}
for c in range(6):
    groups=rng.permutation(np.unique(g[y==c]))
    members={k:list(np.where(g==k)[0]) for k in groups}
    rem=list(groups)
    for part in ['test','val']:
        cnt=0; keep=[]
        for k in rem:
            if cnt+len(members[k])<=45: gs[part]+=members[k]; cnt+=len(members[k])
            else: keep.append(k)
            if cnt==45: keep+= [kk for kk in rem[rem.index(k)+1:]]; break
        rem=keep
    for k in rem: gs['train']+=members[k]
for s in [rs,gs]:
    for k in s: s[k]=sorted(int(i) for i in s[k])
    assert len(set(s['train'])|set(s['val'])|set(s['test']))==N
print('random split sizes',{k:len(v) for k,v in rs.items()},'test leak',round(leak(rs['test'],rs['train']),3),'val leak',round(leak(rs['val'],rs['train']),3))
print('group  split sizes',{k:len(v) for k,v in gs.items()},'test leak',round(leak(gs['test'],gs['train']),3),'val leak',round(leak(gs['val'],gs['train']),3), 'test-val leak', round(leak(gs['test'],gs['val']),3))
print('group test per class',np.bincount(y[gs['test']]),'val',np.bincount(y[gs['val']]),'train',np.bincount(y[gs['train']]))
# per-class leak in random split
print('random-split test leak per class',[round(leak([i for i in rs['test'] if y[i]==c],rs['train']),2) for c in range(6)])
# nested label budgets (stratified by class) within train
for s in [rs,gs]:
    tr=np.array(s['train']); perm={c:rng.permutation(tr[y[tr]==c]) for c in range(6)}
    for frac in [0.2,0.5]:
        s[f'train{int(frac*100)}']=sorted(int(i) for c in range(6) for i in perm[c][:int(round(frac*len(perm[c])))])
    print({k:len(v) for k,v in s.items()})
stats=dict(n_groups_gt1=int(np.sum(np.bincount(g)>1)), n_imgs_in_groups=int(np.sum(np.bincount(g)[g]>1)), pairs=int(len(sel)),
           random_test_leak=float(leak(rs['test'],rs['train'])), group_test_leak=float(leak(gs['test'],gs['train'])),
           random_test_leak_per_class=[float(leak([i for i in rs['test'] if y[i]==c],rs['train'])) for c in range(6)])
json.dump({'random':rs,'group':gs,'groups':g.tolist(),'stats':stats},open('splits.json','w'))
print(stats)
