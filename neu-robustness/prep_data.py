# Build a clean NEU image array from the public NEU-DET mirror (IMAGES + Validation_Images)
import glob, os, re, numpy as np
from PIL import Image
src = '/home/claude/ext/neudet'
files = sorted(glob.glob(f'{src}/IMAGES/*.jpg') + glob.glob(f'{src}/Validation_Images/*.jpg'))
classes = ['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']
X, y, names = [], [], []
maxdiff = 0
for f in files:
    b = os.path.basename(f); m = re.match(r'(.+)_(\d+)\.jpg', b)
    c = m.group(1); assert c in classes, b
    a = np.asarray(Image.open(f).convert('RGB')).astype(np.int16)
    maxdiff = max(maxdiff, int(np.abs(a[...,0]-a[...,1]).max()), int(np.abs(a[...,0]-a[...,2]).max()))
    g = np.asarray(Image.open(f).convert('L'))
    assert g.shape == (200,200), (b, g.shape)
    X.append(g); y.append(classes.index(c)); names.append(b)
X = np.stack(X); y = np.array(y)
assert len(set(names)) == len(names)
print('N', len(X), 'per class', np.bincount(y), 'max channel diff', maxdiff)
# exact duplicates
h = {}
for i,x in enumerate(X): h.setdefault(x.tobytes(), []).append(i)
print('exact duplicate groups', sum(1 for v in h.values() if len(v)>1))
np.savez_compressed('neu.npz', X=X, y=y, names=np.array(names), classes=np.array(classes))
