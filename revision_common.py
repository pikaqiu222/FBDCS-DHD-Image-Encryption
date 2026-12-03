# -*- coding: utf-8 -*-
"""Shared utilities for the four revision experiments; original core is unchanged."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pywt
import fdcs_dh_ref512 as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_revision_new'
IMAGES = {'Cameraman':'cameraman.tif', 'Peppers':'Peppers.tiff',
          'Boat':'boat.512.tiff', 'Baboon':'Baboon.tiff'}
X0, R, SEED = 0.123456, 3.99, 1234
NAMES = ('LH_mask', 'HL_mask', 'HH_mask')


def args_for(desc, rates, repeats=1):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--data-dir', type=Path, default=Path(r'E:\Dataset'))
    p.add_argument('--images', nargs='+', choices=list(IMAGES), default=list(IMAGES))
    p.add_argument('--rates', nargs='+', type=float, default=rates)
    p.add_argument('--repeats', type=int, default=repeats)
    a = p.parse_args()
    if a.repeats < 1 or any(not 0 < r <= 1 for r in a.rates):
        p.error('rates must be in (0,1], repeats >= 1')
    return a


def load_images(args):
    for name in args.images:
        path = args.data_dir / IMAGES[name]
        if not path.is_file():
            raise FileNotFoundError(f'Missing test image: {path}. Use --data-dir to set the directory.')
        yield name, base.read_gray_512(str(path))


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def summarize(rows, by, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row)
    out = []
    for keys, items in groups.items():
        rec = dict(zip(by, keys)); rec['n_trials'] = len(items)
        for metric in metrics:
            values = np.array([float(r.get(metric, np.nan)) for r in items])
            values = values[np.isfinite(values)]
            rec[metric+'_n'] = len(values)
            rec[metric+'_mean'] = float(values.mean()) if len(values) else np.nan
            rec[metric+'_std'] = float(values.std(ddof=1)) if len(values)>1 else np.nan
        out.append(rec)
    return out


def npy_size(arr):
    b = io.BytesIO(); np.save(b, arr, allow_pickle=False)
    return b.tell()


def json_size(obj):
    # Binary UTF-8 serialization, no platform-specific CRLF. No secret is saved.
    return len(json.dumps(obj, ensure_ascii=False, indent=2).encode('utf-8'))


def reference_masks(image):
    _, lh, hl, hh = base.dwt2_haar(image)
    th = base.threshold_and_mask(lh, hl, hh)
    return {k: th[k] for k in NAMES}


@contextmanager
def patch_core(**kwargs):
    old = {k:getattr(base,k) for k in kwargs}
    try:
        for k,v in kwargs.items(): setattr(base,k,v)
        yield
    finally:
        for k,v in old.items(): setattr(base,k,v)


def encrypt_capture(image, rate, x0=X0, seed=SEED):
    # Capture the exact pre-embedding field and original encrypted payload,
    # without changing any operations or permanently modifying the core.
    original = base.embed_2lsb_fixedpoint
    captured = {}
    def capture(h, bits, *args, **kwargs):
        captured['raw'] = h.copy(); captured['bits'] = bits
        return original(h, bits, *args, **kwargs)
    with patch_core(embed_2lsb_fixedpoint=capture):
        hc, phi, key = base.encrypt(image, rate, x0, R, seed)
    return hc, phi, key, captured['raw'], captured['bits']


def decode_masks_safe(bits, key):
    """Same core Huffman/XOR semantics, with a size guard before RLE expansion.
    No repair, original mask, or fallback is used. Guard avoids large allocations
    when attacked bits produce invalid run lengths.
    """
    length = int(key['mask_plain_len'])
    if len(bits) != length: raise ValueError('Payload length mismatch')
    a = np.fromiter((c=='1' for c in bits), dtype=np.uint8)
    d = base.logistic_bits(key['logistic']['x0'], key['logistic']['r'], length, discard=15000)
    plain = ''.join(map(str, (a ^ d).tolist()))
    pos=0; out={}
    for name in NAMES:
        info=key['mask_meta']['per_mask'][name]
        count=int(info['huff_len']); seg=plain[pos:pos+count]; pos+=count
        root=base.huffman_build({int(k):int(v) for k,v in info['freq'].items()})
        runs=base.huffman_decode(seg,root,int(info['nsymbols']))
        shape=tuple(info['shape']); expected=math.prod(shape)
        if sum(runs)!=expected or any(r<=0 for r in runs):
            raise ValueError(f'{name}: invalid run-length total')
        values=(int(info['start'])+np.arange(len(runs)))%2
        out[name]=np.repeat(values.astype(np.uint8),runs).reshape(shape)
    if pos!=length: raise ValueError('Segment length mismatch')
    return out


def mask_metrics(ref_bits, bits, ref_masks, masks=None):
    if len(bits)!=len(ref_bits): raise ValueError('BER requires equal payload lengths')
    result={'BER':sum(a!=b for a,b in zip(ref_bits,bits))/max(1,len(bits)),
            'mask_accuracy':np.nan,'mask_IoU':np.nan,'mask_exact':0}
    if masks is not None:
        a=np.concatenate([ref_masks[n].ravel() for n in NAMES]).astype(bool)
        b=np.concatenate([masks[n].ravel() for n in NAMES]).astype(bool)
        u=np.count_nonzero(a|b)
        result.update(mask_accuracy=float(np.mean(a==b)),
                      mask_IoU=float(np.count_nonzero(a&b)/u) if u else 1.,
                      mask_exact=int(np.array_equal(a,b)))
    return result


def inverse_field(field, key):
    return base.hologram_inverse_to_fused(field,
        key['dynamic_hologram']['x0_hologram'],key['logistic']['r'],**key['optical'])


def reconstruct(fused, phi, key, masks=None):
    # Mirrors original decrypt after the inverse propagation. None disables
    # only support projection (experimental ablation).
    meta=key['fused_meta']; flat=fused.ravel(); m,n=key['LL_shape']; size=m*n
    ny=int(meta['nY']); nh=int(meta['nH'])
    if nh!=3*size: raise ValueError('Unexpected HF dimensions')
    y=flat[:ny].reshape(key['Y_shape'])
    bands=[flat[ny+i*size:ny+(i+1)*size].reshape(m,n) for i in range(3)]
    if masks is not None: bands=[b*masks[k] for b,k in zip(bands,NAMES)]
    ll=base.cs_reconstruct_LL(y,phi,(m,n),lam=2e-3,iters=400)
    image=base.idwt2_haar(ll,*bands)
    if not np.all(np.isfinite(image)): raise ValueError('Nonfinite reconstruction')
    return np.clip(image,0,1)


def quality(image, rec):
    return {'PSNR':float(base.psnr(image,rec)), 'SSIM':float(base.ssim(image,rec))}


def crop_attack(h, ratio, mode, seed):
    hgt,w=h.shape; mask=np.zeros(h.shape,dtype=bool)
    nr=round(hgt*ratio); nc=round(w*ratio)
    if mode=='top': mask[:nr,:]=True
    elif mode=='bottom':
        if nr: mask[-nr:,:]=True
    elif mode=='left': mask[:,:nc]=True
    elif mode=='right':
        if nc: mask[:,-nc:]=True
    elif mode=='center':
        a,b=round(hgt*np.sqrt(ratio)),round(w*np.sqrt(ratio)); i,j=(hgt-a)//2,(w-b)//2
        mask[i:i+a,j:j+b]=True
    elif mode=='random':
        idx=np.random.default_rng(seed).choice(h.size,round(h.size*ratio),replace=False)
        mask.flat[idx]=True
    else: raise ValueError(mode)
    attacked=h.copy(); attacked[mask]=0j
    return attacked,mask


def phase_attack(h, density, seed):
    # Only selected complex samples change. Preserve amplitude at those samples.
    rng=np.random.default_rng(seed); count=round(h.size*density)
    idx=rng.choice(h.size,count,replace=False); rng.shuffle(idx)
    a=h.copy(); mask=np.zeros(h.shape,dtype=bool); mask.flat[idx]=True
    values=np.abs(h.flat[idx]); values[count//2:]*=-1
    a.flat[idx]=values.astype(np.complex128) # phases 0 and pi
    return a,mask


def plot_lines(path, rows, x, y, group, ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.2))
    for name in dict.fromkeys(row[group] for row in rows):
        rs=sorted([r for r in rows if r[group]==name],key=lambda r:r[x])
        ax.plot([r[x] for r in rs],[r[y] for r in rs],'-o',label=str(name))
    ax.set(xlabel=x,ylabel=ylabel); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)
