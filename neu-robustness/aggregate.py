import json, glob, numpy as np, collections
R=collections.defaultdict(list)
for f in sorted(glob.glob('runs/*.json')):
    if 'classical' in f: continue
    r=json.load(open(f)); c=r['config']
    R[(c['split'],c['arch'],c['aug'],c['budget'])].append(r)
def stat(key, field):
    v=[r['summary'][field] for r in R[key]]; return np.mean(v), (np.std(v,ddof=1) if len(v)>1 else 0.0), len(v)
if __name__=='__main__':
    print(f"{'split':6} {'arch':18} {'aug':12} {'b':>3} n  clean_f1   mCorrF1   bright   contr   noise    blur   time(s) best_ep")
    for k in sorted(R):
        rs=R[k]; s=lambda f: f"{np.mean([r['summary'][f] for r in rs]):.3f}"
        print(f"{k[0]:6} {k[1]:18} {k[2]:12} {k[3]:>3} {len(rs)}  {s('clean_f1')}±{np.std([r['summary']['clean_f1'] for r in rs]):.3f} {s('mean_corr_f1')}±{np.std([r['summary']['mean_corr_f1'] for r in rs]):.3f} {s('brightness_f1')} {s('contrast_f1')} {s('gauss_noise_f1')} {s('gauss_blur_f1')} {np.mean([r['train_time_s'] for r in rs]):7.0f} {[r['best_epoch'] for r in rs]}")
