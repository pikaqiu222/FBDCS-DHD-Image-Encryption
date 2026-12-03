# -*- coding: utf-8 -*-
"""Reviewer 1.1 / 3.5: fair row-sampling ablation, plus matched HF support budget."""
from revision_common import *

ADAPTIVE=base.threshold_and_mask
ORIGINAL_MEASURE=base.cs_measure_LL


def hf_fixed(lh,hl,hh):
    sigma=float(np.median(np.abs(hh))/.6745)
    out={'sigma_n':sigma,'threshold_mode':'bayes'}
    for name,band in zip(('LH','HL','HH'),(lh,hl,hh)):
        t=base.bayes_shrink_threshold(band,sigma); mask=(np.abs(band)>t).astype(np.uint8)
        out.update({name:band*mask,name+'_mask':mask,name+'_T':t,name+'_T_mean':t,
                    name+'_T_min':t,name+'_T_max':t,name+'_keep_ratio':float(mask.mean())})
    return out


def hf_matched(lh,hl,hh):
    # Magnitude-only selection with the same per-band support cardinality as
    # the original adaptive threshold. This isolates the spatial allocation.
    adaptive=ADAPTIVE(lh,hl,hh); out=hf_fixed(lh,hl,hh)
    out['threshold_mode']='magnitude_matched'
    for name,band in zip(('LH','HL','HH'),(lh,hl,hh)):
        k=int(adaptive[name+'_mask'].sum()); flat=np.abs(band).ravel()
        ids=np.argsort(-flat,kind='stable')[:k]; mask=np.zeros(flat.size,dtype=np.uint8)
        mask[ids]=1; mask=mask.reshape(band.shape)
        t=float(flat[ids[-1]]) if k else float(flat.max())
        out.update({name:band*mask,name+'_mask':mask,name+'_T':t,name+'_T_mean':t,
                    name+'_T_min':t,name+'_T_max':t,name+'_keep_ratio':float(mask.mean())})
    return out


def measure_random(ll,cr,x0,r):
    m,n=ll.shape; x,slices=pywt.coeffs_to_array(pywt.wavedec2(ll,'haar',level=2,mode='periodization'))
    x=x[:m,:n]; p=max(1,min(round(cr*m),m))
    selected=np.argsort(base.logistic_seq(x0,r,m,discard=15000))[:p]
    phi=np.zeros((p,m),dtype=np.float64); phi[np.arange(p),selected]=1.
    return dict(Y=phi@x,Phi=phi,LL_shape=(m,n),X_shape=(m,n),slices=slices)


def main():
    a=args_for(__doc__,[.3,.9],3); out=OUT/'02_ablation'; rows=[]
    models=[('M1','random','bayes'),('M2','priority','bayes'),('M3','random','adaptive'),
            ('M4','priority','adaptive'),('M5','priority','magnitude_matched')]
    hfs={'bayes':hf_fixed,'adaptive':ADAPTIVE,'magnitude_matched':hf_matched}
    for name,img in load_images(a):
        ll,*_=base.dwt2_haar(img); x,_=pywt.coeffs_to_array(pywt.wavedec2(ll,'haar',level=2,mode='periodization'))
        x=x[:ll.shape[0],:ll.shape[1]]
        for rate in a.rates:
            for trial in range(a.repeats):
                x0=X0 if trial==0 else float(np.random.default_rng(SEED+trial).uniform(.1,.9))
                for model,sampling,hf in models:
                    measure=measure_random if sampling=='random' else ORIGINAL_MEASURE
                    row=dict(image=name,LFMR=rate,trial=trial,x0=x0,model=model,sampling=sampling,hf=hf)
                    try:
                        with patch_core(cs_measure_LL=measure,threshold_and_mask=hfs[hf]):
                            hc,phi,key=base.encrypt(img,rate,x0,R,SEED)
                            rec=base.decrypt(hc,phi,key,fista_iters=400)
                        energy=float(np.sum(x*x)); selected=np.argmax(phi,axis=1)
                        row.update(**quality(img,rec),success=1,actual_LFMR=phi.shape[0]/phi.shape[1],
                                   lowfreq_energy_retained=float(np.sum(x[selected,:]**2)/energy) if energy else np.nan,
                                   **{k:key['thresholds'][k] for k in ('LH_keep_ratio','HL_keep_ratio','HH_keep_ratio')},error='')
                    except Exception as e:
                        row.update(PSNR=np.nan,SSIM=np.nan,success=0,error=str(e))
                    rows.append(row); print(name,rate,trial,model,row['PSNR'],row['error'],flush=True)
                save_csv(out/'ablation_trials.csv',rows)
    metrics=['PSNR','SSIM','lowfreq_energy_retained','LH_keep_ratio','HL_keep_ratio','HH_keep_ratio','success']
    save_csv(out/'ablation_by_image.csv',summarize(rows,['image','LFMR','model'],metrics))
    summary=summarize(rows,['LFMR','model'],metrics); save_csv(out/'ablation_summary.csv',summary)
    plot_lines(out/'ablation_psnr.png',summary,'LFMR','PSNR_mean','model','Mean PSNR (dB; successful trials)')
    print('Saved:',out)

if __name__=='__main__': main()
