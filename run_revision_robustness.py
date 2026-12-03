# -*- coding: utf-8 -*-
"""Reviewer 2.2 / 2.3 / 3.4: unrestricted attacks, BER, mask accuracy and oracle controls."""
from revision_common import *

CROP_RATIOS=[.05,.10,.20,.50]
NOISE_DENSITIES=[.001,.01,.10,.50]
MODES=['bottom','top','left','right','center','random']


def evaluate(img,h,phi,key,bits,ref):
    received=base.extract_2lsb_fixedpoint(h,len(bits)); row=mask_metrics(bits,received,ref)
    row.update(mask_decoded=0,decryption_success=0,PSNR=np.nan,SSIM=np.nan,
               oracle_PSNR=np.nan,oracle_SSIM=np.nan,no_mask_PSNR=np.nan,no_mask_SSIM=np.nan,
               error='',control_error='')
    # Two diagnostic controls use the same damaged holographic field. The
    # correct reference mask is NEVER supplied to the actual decryption branch.
    try:
        fused=inverse_field(base.clear_2lsb_fixedpoint(h),key)
        oracle=reconstruct(fused,phi,key,ref); nomask=reconstruct(fused,phi,key,None)
        row.update(oracle_PSNR=base.psnr(img,oracle),oracle_SSIM=base.ssim(img,oracle),
                   no_mask_PSNR=base.psnr(img,nomask),no_mask_SSIM=base.ssim(img,nomask))
    except Exception as e:
        row['control_error']=str(e); row['error']=str(e); return row,None
    try:
        masks=decode_masks_safe(received,key)
        row.update(mask_metrics(bits,received,ref,masks),mask_decoded=1)
        # Same original recovery formulas with bounded RLE decoding, using only
        # extracted bits; no fallback, repair or re-embedding.
        actual=reconstruct(fused,phi,key,masks)
        row.update(**quality(img,actual),decryption_success=1)
        return row,actual
    except Exception as e:
        row['error']=str(e); return row,None


def main():
    a=args_for(__doc__,[.9],3); out=OUT/'04_robustness'; rows=[]
    for name,img in load_images(a):
        for rate in a.rates:
            hc,phi,key,_,bits=encrypt_capture(img,rate); ref=reference_masks(img)
            def record(kind,mode,target,trial,attacked,mask):
                row,rec=evaluate(img,attacked,phi,key,bits,ref)
                item=dict(image=name,LFMR=rate,attack=kind,mode=mode,target_ratio=target,
                          actual_ratio=float(mask.mean()),trial=trial,seed=SEED+trial,**row)
                if kind=='none' and rec is not None:
                    original=base.decrypt(hc,phi,key,fista_iters=400)
                    if not np.allclose(original,rec,atol=1e-10,rtol=0):
                        raise RuntimeError('Clean reconstruction differs from original decrypt')
                rows.append(item)
                if trial==0:
                    # Never save an oracle image under the actual-decryption name.
                    p=out/'visualizations'/name/f'LFMR_{rate:.2f}'; p.mkdir(parents=True,exist_ok=True)
                    stem=f'{kind}_{mode}_{target:.3f}'
                    base.cv2.imwrite(str(p/(stem+'_attack_mask.png')),mask.astype(np.uint8)*255)
                    if rec is not None: base.write_gray(str(p/(stem+'_actual_recovered.png')),rec)
                print(name,rate,kind,mode,target,trial,'BER=',row['BER'],'success=',row['decryption_success'],flush=True)
            record('none','none',0,0,hc,np.zeros(hc.shape,dtype=bool))
            for mode in MODES:
                for ratio in CROP_RATIOS:
                    for trial in range(a.repeats if mode=='random' else 1):
                        attacked,mask=crop_attack(hc,ratio,mode,SEED+trial)
                        record('crop',mode,ratio,trial,attacked,mask)
            for density in NOISE_DENSITIES:
                for trial in range(a.repeats):
                    attacked,mask=phase_attack(hc,density,SEED+trial)
                    record('noise','phase_0_pi',density,trial,attacked,mask)
            save_csv(out/'robustness_trials.csv',rows)
    metrics=['actual_ratio','BER','mask_accuracy','mask_IoU','mask_exact','mask_decoded','decryption_success',
             'PSNR','SSIM','oracle_PSNR','oracle_SSIM','no_mask_PSNR','no_mask_SSIM']
    save_csv(out/'robustness_by_image.csv',summarize(rows,['image','LFMR','attack','mode','target_ratio'],metrics))
    summary=summarize(rows,['LFMR','attack','mode','target_ratio'],metrics)
    save_csv(out/'robustness_summary.csv',summary)
    for rate in a.rates:
        for kind in ('crop','noise'):
            rs=[r for r in summary if r['attack']==kind and r['LFMR']==rate]
            for y,label in [('BER_mean','Mean payload BER'),('decryption_success_mean','Decryption success fraction'),('PSNR_mean','PSNR (dB; successful trials only)')]:
                plot_lines(out/f'{kind}_{rate:.2f}_{y}.png',rs,'target_ratio',y,'mode',label)
    print('Saved:',out)

if __name__=='__main__': main()
