# -*- coding: utf-8 -*-
"""Reviewer 1.2 / 3.1 / 3.2 / 3.3: actual serialized data overhead."""
from revision_common import *


def main():
    a=args_for(__doc__,[.3,.5,.7,.8,.9,.95]); out=OUT/'01_overhead'; rows=[]
    for name,img in load_images(a):
        for rate in a.rates:
            h,phi,key=base.encrypt(img,rate,X0,R,SEED)
            f=key['fused_meta']; nv=f['nY']+f['nH']; orig=img.size
            hb,pb,jb=npy_size(h),npy_size(phi),json_size(key)
            total=hb+pb+jb; mask_bits=key['mask_plain_len']; cap=4*h.size
            row=dict(image=name,LFMR=rate,actual_LFMR=phi.shape[0]/phi.shape[1],
                original_bytes_8bit=orig,fused_length=nv,coefficient_reduction=1-nv/orig,
                padding=f['npad'],hologram_height=h.shape[0],hologram_width=h.shape[1],
                cipher_dtype=str(h.dtype),cipher_array_bytes=h.nbytes,cipher_npy_bytes=hb,
                phi_npy_bytes=pb,key_json_bytes=jb,total_bytes=total,auxiliary_bytes=pb+jb,
                size_ratio=total/orig,system_reduction=1-total/orig,bpp=8*total/orig,
                original_mask_bits=3*int(np.prod(key['LL_shape'])),encoded_mask_bits=mask_bits,
                encoded_mask_packed_bytes=(mask_bits+7)//8,mask_metadata_json_bytes=json_size(key['mask_meta']),
                embedding_capacity_bits=cap,embedding_utilization=mask_bits/cap,
                **{k:key['thresholds'][k] for k in ('LH_keep_ratio','HL_keep_ratio','HH_keep_ratio')})
            # The embedded payload is already in the hologram: do not double count.
            rows.append(row); save_csv(out/'storage_overhead.csv',rows)
            print(name,rate,h.shape,h.dtype,'total bytes:',total,flush=True)
    summary=summarize(rows,['LFMR'],['coefficient_reduction','total_bytes','bpp','size_ratio','embedding_utilization'])
    save_csv(out/'storage_summary.csv',summary)
    plot_lines(out/'storage_bpp.png',rows,'LFMR','bpp','image','Total bits per original pixel')
    print('Saved:',out)

if __name__=='__main__': main()
