# -*- coding: utf-8 -*-
"""Reviewer 3.2: no mask vs separately transmitted mask vs embedded mask."""
from revision_common import *
import copy


def phase_entropy(h):
    phase=np.clip((np.angle(h)+np.pi)/(2*np.pi)*255,0,255).astype(np.uint8)
    p=np.bincount(phase.ravel(),minlength=256)/phase.size; p=p[p>0]
    return float(-np.sum(p*np.log2(p)))


def main():
    a=args_for(__doc__,[.9]); out=OUT/'03_mask_ablation'; rows=[]
    for name,img in load_images(a):
        for rate in a.rates:
            hc,phi,key,raw,bits=encrypt_capture(img,rate)
            ref=reference_masks(img); extracted=base.extract_2lsb_fixedpoint(hc,len(bits))
            raw_fused=inverse_field(raw,key); clear_fused=inverse_field(base.clear_2lsb_fixedpoint(hc),key)
            no_key=copy.deepcopy(key); no_key.pop('mask_meta'); no_key.pop('mask_plain_len')
            no_key['method']['mask_embedding']='none'
            separate_key=copy.deepcopy(key); separate_key['method']['mask_embedding']='separate_payload'
            # B uses the same encrypted bitstream, packed into bytes. It assumes
            # correct delivery of the separate protected auxiliary payload.
            packed=np.packbits(np.fromiter((b=='1' for b in bits),dtype=np.uint8)).tobytes()
            separate_bits=''.join(map(str,np.unpackbits(np.frombuffer(packed,dtype=np.uint8))[:len(bits)].tolist()))
            for model,field,fused,ks,extra in [
                ('A_no_mask',raw,raw_fused,no_key,0),
                ('B_separate_mask',raw,raw_fused,separate_key,len(packed)),
                ('C_self_embedded',hc,clear_fused,key,0),
                ('D_same_carrier_no_projection',hc,clear_fused,key,0)]:
                hbytes=npy_size(field); pbytes=npy_size(phi); jbytes=json_size(ks)
                total=hbytes+pbytes+jbytes+extra
                row=dict(image=name,LFMR=rate,model=model,cipher_npy_bytes=hbytes,phi_npy_bytes=pbytes,
                    key_json_bytes=jbytes,separate_mask_bytes=extra,total_bytes=total,bpp=8*total/img.size,
                    payload_bits=0 if model=='A_no_mask' else len(bits),
                    phase_entropy_8bit=phase_entropy(field),
                    carrier_relative_l2=float(np.linalg.norm(field-raw)/max(np.linalg.norm(raw),1e-30)),
                    mask_accuracy=np.nan,mask_IoU=np.nan,BER=np.nan,mask_exact=np.nan,success=0,error='')
                try:
                    masks=None
                    if model in ('B_separate_mask','C_self_embedded'):
                        received=separate_bits if model=='B_separate_mask' else extracted
                        row['BER']=mask_metrics(bits,received,ref)['BER']
                        masks=decode_masks_safe(received,key)
                        row.update(mask_metrics(bits,received,ref,masks))
                    if model=='C_self_embedded':
                        # Use the unchanged official decrypt, after guarding invalid RLE.
                        rec=base.decrypt(hc,phi,key,fista_iters=400)
                        assert np.allclose(rec,reconstruct(fused,phi,key,masks),atol=1e-10,rtol=0), 'Reconstruction mismatch'
                    else: rec=reconstruct(fused,phi,key,masks)
                    row.update(**quality(img,rec),success=1)
                    p=out/'recovered'; p.mkdir(parents=True,exist_ok=True)
                    base.write_gray(str(p/f'{name}_{rate:.2f}_{model}.png'),rec)
                except Exception as e: row.update(PSNR=np.nan,SSIM=np.nan,error=str(e))
                rows.append(row); print(name,rate,model,row['PSNR'],row['error'],flush=True)
            save_csv(out/'mask_ablation.csv',rows)
    metrics=['PSNR','SSIM','total_bytes','bpp','BER','mask_accuracy','mask_IoU','phase_entropy_8bit','success']
    save_csv(out/'mask_ablation_summary.csv',summarize(rows,['LFMR','model'],metrics))
    print('Saved:',out)

if __name__=='__main__': main()
