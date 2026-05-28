#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, math, time, json, traceback, sys
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path.home()/'Desktop'/'temporal_membranes_revision_reviewers12_outputs'
EPS=1e-12

def now(): return time.strftime('%Y-%m-%d %H:%M:%S')
def log(msg, lf=None):
    s=f'[{now()}] {msg}'; print(s, flush=True)
    if lf:
        with open(lf,'a',encoding='utf-8') as f: f.write(s+'\n')
def sem(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    return float(np.std(a,ddof=1)/np.sqrt(len(a))) if len(a)>1 else np.nan
def mean(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else np.nan
def med(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else np.nan

def interp(x0,y0,x1,y1,thr):
    if abs(y1-y0)<EPS: return float(x1)
    a=(thr-y0)/(y1-y0); a=max(0,min(1,a))
    return float(x0+a*(x1-x0))

@dataclass
class SimConfig:
    gamma: float=1.0; beta: float=2.0; tau: float=1.0; sigma: float=0.1
    delay_spread_rel: float=0.0; n_steps: int=120000; warmup_time_factor: float=100.0
    max_lag_fraction: float=0.30; mi_bins: int=30; seed: int=0
    distributed_delay: bool=False; dt_factor: float=0.01

def compute_dt(gamma,tau,dt_factor=0.01):
    return float(dt_factor*min(tau,1/gamma))

def simulate(cfg):
    rng=np.random.default_rng(cfg.seed); dt=compute_dt(cfg.gamma,cfg.tau,cfg.dt_factor)
    d_nom=max(1,int(round(cfg.tau/dt)))
    d_max=max(1,int(math.ceil(cfg.tau*(1+cfg.delay_spread_rel)/dt))+3) if cfg.distributed_delay else d_nom+3
    warm=int(round((cfg.warmup_time_factor/cfg.gamma)/dt)); total=warm+cfg.n_steps
    sd=cfg.sigma/math.sqrt(max(2*cfg.gamma,EPS)) if cfg.sigma>0 else 1e-6
    buf=np.random.default_rng(cfg.seed+999).normal(0,sd,size=d_max+5)
    x=float(buf[-1]); rec=np.empty(cfg.n_steps)
    for n in range(total):
        if cfg.distributed_delay and cfg.delay_spread_rel>0:
            lo=max(cfg.tau*(1-cfg.delay_spread_rel),dt); hi=max(cfg.tau*(1+cfg.delay_spread_rel),lo+dt)
            d=max(1,int(round(rng.uniform(lo,hi)/dt))); d=min(d,len(buf)-2)
        else:
            d=min(d_nom,len(buf)-2)
        drift=-cfg.gamma*x-cfg.beta*math.tanh(float(buf[-d]))
        x=x+drift*dt+cfg.sigma*rng.normal()*math.sqrt(dt)
        buf[:-1]=buf[1:]; buf[-1]=x
        if n>=warm: rec[n-warm]=x
    return rec,dt,warm,d_nom

def acf_fft(x,max_lag):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<10: return np.full(max_lag+1,np.nan)
    x=x-np.mean(x); v=np.var(x)
    if v<=EPS: return np.full(max_lag+1,np.nan)
    max_lag=min(max_lag,n-2); nfft=1 << (2*n-1).bit_length()
    fx=np.fft.rfft(x,n=nfft); ac=np.fft.irfft(fx*np.conjugate(fx),n=nfft)[:max_lag+1]
    ac=ac/np.arange(n,n-max_lag-1,-1)/v
    return ac

def tcorr(acf,dt):
    thr=1/math.e
    if acf is None or len(acf)<3 or not np.isfinite(acf[0]): return 'invalid_acf','none',np.nan,np.nan,np.nan
    mn=float(np.nanmin(acf)); last=float(acf[-1]) if np.isfinite(acf[-1]) else np.nan
    if acf[0] < thr: return 'initial_below_threshold','none',0.0,mn,last
    for k in range(1,len(acf)):
        y0,y1=acf[k-1],acf[k]
        if np.isfinite(y0) and np.isfinite(y1) and y0>thr and y1<=thr:
            return 'downward_crossing','above_to_below',interp((k-1)*dt,y0,k*dt,y1,thr),mn,last
    return 'no_crossing','none',np.nan,mn,last

def mi_now_past(x,tau,dt,bins=30):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; d=int(round(tau/dt))
    if d<1 or len(x)<=d+100: return np.nan,0
    now=x[d:]; past=x[:-d]
    lo,hi=np.percentile(now,[1,99]); m=(now>=lo)&(now<=hi)&np.isfinite(past)
    now=now[m]; past=past[m]
    if len(now)<100: return np.nan,len(now)
    h,_,_=np.histogram2d(now,past,bins=bins); tot=h.sum()
    if tot<=0: return np.nan,len(now)
    p=h/tot; px=p.sum(axis=1); py=p.sum(axis=0); denom=px[:,None]*py[None,:]
    ok=(p>0)&(denom>0); val=float(np.sum(p[ok]*np.log(p[ok]/denom[ok])))
    return max(0.0,val),len(now)

def single(cfg):
    x,dt,warm,d=simulate(cfg); maxlag=max(10,min(int(round(cfg.max_lag_fraction*len(x))),len(x)-2)); maxt=maxlag*dt
    ac=acf_fft(x,maxlag); st,di,t,mn,last=tcorr(ac,dt)
    if st=='downward_crossing': chi=cfg.gamma*t; valid=1; cens=0
    elif st=='initial_below_threshold': chi=0.0; valid=1; cens=0
    else: chi=np.nan; valid=0; cens=1 if st=='no_crossing' else 0
    chilb=cfg.gamma*maxt if cens else chi
    mi,nmi=mi_now_past(x,cfg.tau,dt,cfg.mi_bins)
    return dict(gamma=cfg.gamma,beta=cfg.beta,tau=cfg.tau,sigma=cfg.sigma,delay_spread_rel=cfg.delay_spread_rel,seed=cfg.seed,dt=dt,n_steps=cfg.n_steps,warmup_steps=warm,max_lag_steps=maxlag,max_lag_time=maxt,delay_steps_nominal=d,t_corr_over_tau=(t/cfg.tau if np.isfinite(t) else np.nan),k_corr_over_delay_steps=((t/dt)/d if np.isfinite(t) and d>0 else np.nan),t_corr_minus_tau=(t-cfg.tau if np.isfinite(t) else np.nan),acf_status=st,acf_first_crossing_direction=di,t_corr=t,chi_primary=chi,chi_censored_lower=chilb,mi=mi,x_mean=float(np.mean(x)),x_sd=float(np.std(x,ddof=1)),x_min=float(np.min(x)),x_max=float(np.max(x)),acf0=float(ac[0]) if len(ac)>0 and np.isfinite(ac[0]) else np.nan,acf_min_scanned=mn,acf_at_max_lag=last,valid_chi=valid,censored=cens,valid_mi=int(np.isfinite(mi)))

def run_condition(label,cfg,n_reps,lf,prefix=''):
    rows=[]; t0=time.time()
    for r in range(n_reps):
        c=SimConfig(**asdict(cfg)); c.seed=cfg.seed+r
        if r==0 or r+1==n_reps: log(f'{prefix}{label}: rep {r+1}/{n_reps}, elapsed={time.time()-t0:.1f}s',lf)
        try: row=single(c)
        except Exception as e:
            log(f'ERROR {label} rep {r}: {e}',lf); traceback.print_exc(); row=dict(gamma=c.gamma,beta=c.beta,tau=c.tau,sigma=c.sigma,delay_spread_rel=c.delay_spread_rel,seed=c.seed,dt=np.nan,n_steps=c.n_steps,warmup_steps=np.nan,max_lag_steps=np.nan,max_lag_time=np.nan,delay_steps_nominal=np.nan,t_corr_over_tau=np.nan,k_corr_over_delay_steps=np.nan,t_corr_minus_tau=np.nan,acf_status='error',acf_first_crossing_direction='none',t_corr=np.nan,chi_primary=np.nan,chi_censored_lower=np.nan,mi=np.nan,x_mean=np.nan,x_sd=np.nan,x_min=np.nan,x_max=np.nan,acf0=np.nan,acf_min_scanned=np.nan,acf_at_max_lag=np.nan,valid_chi=0,censored=0,valid_mi=0)
        row['condition_label']=label; rows.append(row)
    return pd.DataFrame(rows)

def aggregate(df,cols):
    recs=[]
    for keys,g in df.groupby(cols,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        r={c:v for c,v in zip(cols,keys)}; n=len(g); cv=g.chi_primary.to_numpy(float); cv=cv[np.isfinite(cv)]; cl=g.chi_censored_lower.to_numpy(float); cl=cl[np.isfinite(cl)]; mv=g.mi.to_numpy(float); mv=mv[np.isfinite(mv)]
        r.update(n_total=n,n_valid_chi=int(g.valid_chi.sum()),n_censored=int(g.censored.sum()),valid_fraction=float(g.valid_chi.sum()/n),censored_fraction=float(g.censored.sum()/n),n_valid_mi=int(g.valid_mi.sum()),chi_mean=mean(cv),chi_sem=sem(cv),chi_median=med(cv),chi_censored_lower_mean=mean(cl),chi_censored_lower_sem=sem(cl),t_corr_mean=mean(g.t_corr),t_corr_sem=sem(g.t_corr),t_corr_over_tau_mean=mean(g.t_corr_over_tau) if 't_corr_over_tau' in g else np.nan,t_corr_over_tau_sem=sem(g.t_corr_over_tau) if 't_corr_over_tau' in g else np.nan,k_corr_over_delay_steps_mean=mean(g.k_corr_over_delay_steps) if 'k_corr_over_delay_steps' in g else np.nan,k_corr_over_delay_steps_sem=sem(g.k_corr_over_delay_steps) if 'k_corr_over_delay_steps' in g else np.nan,t_corr_minus_tau_mean=mean(g.t_corr_minus_tau) if 't_corr_minus_tau' in g else np.nan,t_corr_minus_tau_sem=sem(g.t_corr_minus_tau) if 't_corr_minus_tau' in g else np.nan,mi_mean=mean(mv),mi_sem=sem(mv),acf_min_mean=mean(g.acf_min_scanned),acf_at_max_lag_mean=mean(g.acf_at_max_lag),x_sd_mean=mean(g.x_sd))
        for st in ['downward_crossing','no_crossing','initial_below_threshold','invalid_acf','error']:
            r[f'acf_status_{st}_n']=int((g.acf_status==st).sum()); r[f'acf_status_{st}_fraction']=float((g.acf_status==st).sum()/n)
        recs.append(r)
    return pd.DataFrame(recs)

def first_cross(summary):
    s=summary.sort_values('tau'); tau=s.tau.to_numpy(float); chi=s.chi_mean.to_numpy(float); ok=np.isfinite(tau)&np.isfinite(chi); tau=tau[ok]; chi=chi[ok]
    for i in range(1,len(tau)):
        if chi[i-1]<1 and chi[i]>=1: return interp(tau[i-1],chi[i-1],tau[i],chi[i],1.0)
    return np.nan

def params(mode):
    if mode=='smoke':
        return dict(n_reps_main=2,n_reps_light=1,n_steps_main=2000,n_steps_light=1500,tau_extended=np.array([0.05,0.5,1.0,2.0,5.0]),tau_multibeta=np.array([0.1,1.0,2.0]),beta_values=np.array([1.0,2.0]),gamma_values=np.array([0.5,1.0]),delay_spreads=np.array([0.0,0.2]),sigma_values=np.array([0.01,0.1]))
    tau_ext=np.unique(np.concatenate([np.linspace(0.05,1.4,16),np.linspace(1.5,2.5,21),np.linspace(2.6,3.0,5),np.linspace(3.5,10,14),np.linspace(12,30,10)]))
    tau_mb=np.unique(np.concatenate([np.linspace(0.05,1.4,12),np.linspace(1.5,2.5,11),np.linspace(3,10,8),np.linspace(12,20,5)]))
    return dict(n_reps_main=30,n_reps_light=20,n_steps_main=120000,n_steps_light=80000,tau_extended=tau_ext,tau_multibeta=tau_mb,beta_values=np.array([1,1.5,2,2.5,3,3.5]),gamma_values=np.array([0.5,1,2]),delay_spreads=np.array([0,.05,.1,.15,.2,.25,.3,.35,.4]),sigma_values=np.array([.01,.05,.1,.15,.2,.3,.4,.5,.7,1.0]))

def save_stage(name, rows, cols):
    raw=pd.concat(rows,ignore_index=True); summ=aggregate(raw,cols); raw.to_csv(OUTPUT_DIR/f'{name}_raw.csv',index=False); summ.to_csv(OUTPUT_DIR/f'{name}_summary.csv',index=False); return raw,summ


def stage_file_paths(stage_name):
    return OUTPUT_DIR/f'{stage_name}_raw.csv', OUTPUT_DIR/f'{stage_name}_summary.csv'

def read_stage(stage_name, cols, resume, lf):
    raw_path, summary_path = stage_file_paths(stage_name)
    if resume and raw_path.exists() and raw_path.stat().st_size > 0:
        try:
            raw=pd.read_csv(raw_path)
            if len(raw)>0:
                summary=aggregate(raw,cols)
                summary.to_csv(summary_path,index=False)
                log(f'[Resume] loaded {stage_name}: raw rows={len(raw)}, conditions={raw.condition_label.nunique() if "condition_label" in raw else "NA"}',lf)
                return raw, summary
        except Exception as e:
            log(f'[Resume] could not load {stage_name}; rerunning stage. Reason: {e}',lf)
    return pd.DataFrame(), pd.DataFrame()

def condition_is_complete(raw, label, n_reps, cfg):
    if raw is None or len(raw)==0 or 'condition_label' not in raw.columns:
        return False
    g=raw[raw['condition_label']==label]
    if len(g) < n_reps:
        return False
    # Avoid accidentally accepting smoke-mode or outdated-condition rows during a full run.
    checks={
        'gamma': cfg.gamma,
        'beta': cfg.beta,
        'tau': cfg.tau,
        'sigma': cfg.sigma,
        'delay_spread_rel': cfg.delay_spread_rel,
        'n_steps': cfg.n_steps,
    }
    for col,val in checks.items():
        if col not in g.columns:
            return False
        got=float(g[col].iloc[0])
        if not np.isfinite(got) or abs(got-float(val)) > max(1e-9, 1e-7*max(1.0,abs(float(val)))):
            return False
    return True

def drop_condition(raw, label):
    if raw is None or len(raw)==0 or 'condition_label' not in raw.columns:
        return pd.DataFrame()
    return raw[raw['condition_label']!=label].copy()

def checkpoint_stage(stage_name, raw, cols, lf):
    raw_path, summary_path = stage_file_paths(stage_name)
    raw.to_csv(raw_path,index=False)
    summary=aggregate(raw,cols) if len(raw)>0 else pd.DataFrame()
    summary.to_csv(summary_path,index=False)
    log(f'[Checkpoint] {stage_name}: raw rows={len(raw)}, conditions={raw.condition_label.nunique() if len(raw)>0 and "condition_label" in raw else 0}',lf)
    return raw, summary

def append_condition_with_resume(stage_name, raw, label, cfg, n_reps, lf, prefix, cols, extra_assign=None):
    if condition_is_complete(raw,label,n_reps,cfg):
        log(f'[Resume] skip complete condition: {stage_name} / {label}',lf)
        return raw, aggregate(raw,cols)
    # If a condition is present but incomplete or stale, remove it and rerun cleanly.
    if len(raw)>0 and 'condition_label' in raw.columns and (raw['condition_label']==label).any():
        old_n=int((raw['condition_label']==label).sum())
        log(f'[Resume] rerun incomplete/stale condition: {stage_name} / {label} old_rows={old_n}',lf)
        raw=drop_condition(raw,label)
    df=run_condition(label,cfg,n_reps,lf,prefix)
    if extra_assign:
        for k,v in extra_assign.items():
            df[k]=v
    raw=pd.concat([raw,df],ignore_index=True,sort=False) if len(raw)>0 else df
    raw, summary=checkpoint_stage(stage_name,raw,cols,lf)
    return raw, summary

def run_all(p,lf,resume=False):
    # Stage 1: extended delay sweep
    stage='stage1_extended_tau'
    cols1=['analysis','gamma','beta','tau','sigma','delay_spread_rel']
    ext_raw,ext_sum=read_stage(stage,cols1,resume,lf)
    log('[Stage 1/5] Extended tau',lf)
    for i,tau in enumerate(p['tau_extended']):
        label=f'extended_tau={float(tau):.8g}'
        log(f'[Stage 1/5] condition {i+1}/{len(p["tau_extended"])} tau={tau}',lf)
        cfg=SimConfig(tau=float(tau),n_steps=p['n_steps_main'],seed=100000+i*1000)
        ext_raw,ext_sum=append_condition_with_resume(stage,ext_raw,label,cfg,p['n_reps_main'],lf,'[Stage 1] ',cols1,{'analysis':'extended_tau'})
    if len(ext_sum)==0:
        ext_sum=aggregate(ext_raw,cols1)
    tau_c=first_cross(ext_sum); log(f'tau_c={tau_c}',lf)

    # Stage 2: multi-beta tau sweep
    stage='stage2_multibeta_tau'
    cols2=['analysis','gamma','beta','tau','sigma','delay_spread_rel']
    mb_raw,mb_sum=read_stage(stage,cols2,resume,lf)
    total=len(p['beta_values'])*len(p['tau_multibeta']); c=0; log('[Stage 2/5] Multi beta',lf)
    for bi,beta in enumerate(p['beta_values']):
        for ti,tau in enumerate(p['tau_multibeta']):
            c+=1; label=f'beta={float(beta):.8g}_tau={float(tau):.8g}'
            log(f'[Stage 2/5] condition {c}/{total} beta={beta} tau={tau}',lf)
            cfg=SimConfig(beta=float(beta),tau=float(tau),n_steps=p['n_steps_light'],seed=200000+bi*100000+ti*1000)
            mb_raw,mb_sum=append_condition_with_resume(stage,mb_raw,label,cfg,p['n_reps_light'],lf,'[Stage 2] ',cols2,{'analysis':'multibeta_tau'})
    if len(mb_sum)==0:
        mb_sum=aggregate(mb_raw,cols2)

    # Stage 3: gamma scaling
    stage='stage3_gamma_scaling'
    cols3=['analysis','gamma','beta','beta_over_gamma','tau','gamma_tau','sigma','sigma_over_sqrt_gamma','delay_spread_rel']
    gamma_raw,gamma_sum=read_stage(stage,cols3,resume,lf)
    gt_grid=np.array([0.1,1.0,2.0,5.0]) if p['n_reps_main']<=3 else np.unique(np.concatenate([np.linspace(.05,1.4,10),np.linspace(1.5,2.5,9),np.linspace(3,10,8)]))
    total=len(p['gamma_values'])*len(gt_grid); c=0; log('[Stage 3/5] Gamma scaling',lf)
    for gi,gamma in enumerate(p['gamma_values']):
        beta=2*gamma; sigma=.1*math.sqrt(gamma)
        for j,gt in enumerate(gt_grid):
            c+=1; tau=float(gt/gamma); label=f'gamma={float(gamma):.8g}_gt={float(gt):.8g}'
            log(f'[Stage 3/5] condition {c}/{total} gamma={gamma} gamma_tau={gt}',lf)
            cfg=SimConfig(gamma=float(gamma),beta=float(beta),tau=tau,sigma=float(sigma),n_steps=p['n_steps_light'],seed=300000+gi*100000+j*1000)
            gamma_raw,gamma_sum=append_condition_with_resume(stage,gamma_raw,label,cfg,p['n_reps_light'],lf,'[Stage 3] ',cols3,{'analysis':'gamma_scaling','gamma_tau':float(gt),'beta_over_gamma':2.0,'sigma_over_sqrt_gamma':0.1})
    if len(gamma_sum)==0:
        gamma_sum=aggregate(gamma_raw,cols3)

    # Stage 4: near-threshold sensitivity
    stage='stage4_near_threshold_sensitivity'
    cols4=['analysis','threshold_condition','gamma','beta','tau','sigma','delay_spread_rel']
    near_raw,near_sum=read_stage(stage,cols4,resume,lf)
    near=2.0 if not np.isfinite(tau_c) else float(tau_c)
    tauconds=[('subthreshold_tau1',1.0),('near_threshold_tauc',near)]
    log('[Stage 4/5] Near-threshold sensitivity',lf)
    count=0
    for name,tau in tauconds:
        for ds in p['delay_spreads']:
            count+=1; label=f'disp_{name}_tau={float(tau):.8g}_spread={float(ds):.8g}'
            cfg=SimConfig(tau=float(tau),delay_spread_rel=float(ds),distributed_delay=bool(ds>0),n_steps=p['n_steps_light'],seed=400000+count*1000)
            near_raw,near_sum=append_condition_with_resume(stage,near_raw,label,cfg,p['n_reps_light'],lf,'[Stage 4] ',cols4,{'analysis':'near_threshold_delay_dispersion','threshold_condition':name})
        for sig in p['sigma_values']:
            count+=1; label=f'noise_{name}_tau={float(tau):.8g}_sigma={float(sig):.8g}'
            cfg=SimConfig(tau=float(tau),sigma=float(sig),n_steps=p['n_steps_light'],seed=500000+count*1000)
            near_raw,near_sum=append_condition_with_resume(stage,near_raw,label,cfg,p['n_reps_light'],lf,'[Stage 4] ',cols4,{'analysis':'near_threshold_noise','threshold_condition':name})
    if len(near_sum)==0:
        near_sum=aggregate(near_raw,cols4)

    # Consolidated outputs and diagnostics are cheap; always refresh them.
    allraw=pd.concat([ext_raw,mb_raw,gamma_raw,near_raw],ignore_index=True,sort=False)
    allraw.to_csv(OUTPUT_DIR/'all_revision_raw_runs.csv',index=False)
    allsum=pd.concat([ext_sum,mb_sum,gamma_sum,near_sum],ignore_index=True,sort=False)
    allsum.to_csv(OUTPUT_DIR/'all_revision_condition_summary.csv',index=False)
    diag=aggregate(allraw,[c for c in ['analysis','gamma','beta','tau','sigma','delay_spread_rel'] if c in allraw.columns])
    diag['conclusion_primary_chi_gt_1']=diag.chi_mean>1
    diag['conclusion_censored_lower_chi_gt_1']=diag.chi_censored_lower_mean>1
    diag['conclusion_changed_by_censoring']=diag.conclusion_primary_chi_gt_1!=diag.conclusion_censored_lower_chi_gt_1
    diag.to_csv(OUTPUT_DIR/'stage5_acf_censoring_diagnostics.csv',index=False)
    return ext_sum,mb_sum,gamma_sum,near_sum,diag


def hopf_tau(gamma, beta):
    """Analytical Hopf delay for inhibitory delayed feedback, defined for beta > gamma."""
    gamma=float(gamma); beta=float(beta)
    if beta <= gamma:
        return np.nan
    return float(math.acos(-gamma/beta) / math.sqrt(beta*beta - gamma*gamma))

def beta_boundary_table(mb):
    rows=[]
    for b,g in mb.groupby('beta'):
        tc=first_cross(g)
        rows.append(dict(gamma=float(g.gamma.iloc[0]) if 'gamma' in g else 1.0,
                         beta=float(b), tau_c=tc, tau_hopf=hopf_tau(float(g.gamma.iloc[0]) if 'gamma' in g else 1.0,float(b)),
                         tau_c_minus_tau_hopf=(tc-hopf_tau(float(g.gamma.iloc[0]) if 'gamma' in g else 1.0,float(b)) if np.isfinite(tc) else np.nan)))
    out=pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR/'operational_boundary_hopf_summary.csv',index=False)
    return out

def figs(ext,mb,gam,near,diag,lf):
    fd=OUTPUT_DIR/'figures'; fd.mkdir(exist_ok=True)
    def finish(name): plt.tight_layout(); plt.savefig(fd/name,dpi=200); plt.close()
    plt.figure(figsize=(7,5)); e=ext.sort_values('tau'); plt.errorbar(e.tau,e.chi_mean,yerr=e.chi_sem,marker='o',capsize=2); plt.axhline(1,ls='--'); plt.xlabel('Delay τ'); plt.ylabel('χ'); plt.title('Fig. 1. Extended delay dependence of χ'); finish('fig1_extended_tau_chi.png')
    plt.figure(figsize=(7,5));
    for b,g in mb.groupby('beta'):
        g=g.sort_values('tau'); plt.plot(g.tau,g.chi_mean,marker='o',label=f'β={b:g}')
    plt.axhline(1,ls='--'); plt.xlabel('Delay τ'); plt.ylabel('χ'); plt.legend(); plt.title('Fig. 2. χ vs τ across β'); finish('fig2_multibeta_chi_tau.png')
    plt.figure(figsize=(7,5));
    for gm,g in gam.groupby('gamma'):
        g=g.sort_values('gamma_tau'); plt.plot(g.gamma_tau,g.chi_mean,marker='o',label=f'γ={gm:g}')
    plt.axhline(1,ls='--'); plt.xlabel('γτ'); plt.ylabel('χ'); plt.legend(); plt.title('Fig. 3. γτ scaling'); finish('fig3_gamma_scaling.png')
    d=near[near.analysis=='near_threshold_delay_dispersion']; plt.figure(figsize=(7,5));
    for cond,g in d.groupby('threshold_condition'):
        g=g.sort_values('delay_spread_rel'); plt.errorbar(g.delay_spread_rel,g.chi_mean,yerr=g.chi_sem,marker='o',capsize=2,label=cond)
    plt.axhline(1,ls='--'); plt.xlabel('Δτ/τ'); plt.ylabel('χ'); plt.legend(); plt.title('Fig. 4. Delay dispersion sensitivity'); finish('fig4_near_threshold_delay_dispersion.png')
    d=near[near.analysis=='near_threshold_noise']; plt.figure(figsize=(7,5));
    for cond,g in d.groupby('threshold_condition'):
        g=g.sort_values('sigma'); plt.errorbar(g.sigma,g.chi_mean,yerr=g.chi_sem,marker='o',capsize=2,label=cond)
    plt.axhline(1,ls='--'); plt.xlabel('σ'); plt.ylabel('χ'); plt.legend(); plt.title('Fig. 5. Noise sensitivity'); finish('fig5_near_threshold_noise.png')
    plt.figure(figsize=(7,5)); plt.plot(e.tau,e.valid_fraction,marker='o',label='valid'); plt.plot(e.tau,e.censored_fraction,marker='s',label='censored'); plt.ylim(-.05,1.05); plt.xlabel('τ'); plt.ylabel('fraction'); plt.legend(); plt.title('Fig. 6. ACF crossing diagnostics'); finish('fig6_acf_censoring_diagnostics.png')
    # Reviewer 2: explicit operational χ=1 boundary vs Hopf boundary
    try:
        bt=beta_boundary_table(mb)
        plt.figure(figsize=(7,5))
        # Show sampled β-specific operational boundary and analytical Hopf reference.
        plt.plot(bt.beta, bt.tau_c, marker='o', linewidth=2, label='operational χ=1 boundary')
        plt.plot(bt.beta, bt.tau_hopf, marker='s', linestyle='--', linewidth=1.5, label='analytical Hopf boundary')
        plt.xlabel('Feedback strength β')
        plt.ylabel('Critical delay τ')
        plt.title('Fig. 7. Operational χ=1 boundary and Hopf boundary')
        plt.legend()
        finish('fig7_operational_boundary_vs_hopf.png')
    except Exception as e:
        log(f'[Figures] failed operational boundary figure: {e}',lf)
    # Reviewer 2: critical ACF lag is not assumed to equal the imposed delay
    try:
        plt.figure(figsize=(7,5))
        e=ext.sort_values('tau')
        plt.errorbar(e.tau,e.t_corr_over_tau_mean,yerr=e.t_corr_over_tau_sem,marker='o',capsize=2,label='T_corr / τ')
        plt.axhline(1,ls='--',linewidth=1)
        plt.xlabel('Delay τ')
        plt.ylabel('T_corr / τ')
        plt.title('Fig. 8. Correlation time relative to imposed delay')
        plt.legend()
        finish('fig8_tcorr_over_tau.png')
    except Exception as e:
        log(f'[Figures] failed Tcorr/tau figure: {e}',lf)
    log('[Figures] saved',lf)

def report(p,ext,mb,gam,near,diag,lf):
    tau_c=first_cross(ext); path=OUTPUT_DIR/'revision_analysis_report.txt'
    with open(path,'w',encoding='utf-8') as f:
        f.write('Temporal Membranes Revision Analysis Report\n==========================================\n\n')
        f.write(f'Generated: {now()}\nMode parameters: main reps={p["n_reps_main"]}, light reps={p["n_reps_light"]}\n\n')
        f.write('1. Extended-delay sweep\n')
        f.write(f'Estimated tau_c: {tau_c}\n')
        last=ext.sort_values('tau').iloc[-1]; f.write(f'Max tau={last.tau}, chi_mean={last.chi_mean}, MI_mean={last.mi_mean}\n\n')
        f.write('2. Multi-beta crossings\n')
        for b,g in mb.groupby('beta'): f.write(f'beta={b}: tau_c={first_cross(g)}\n')
        f.write('\n3. Gamma scaling tested under fixed beta/gamma=2.\n')
        f.write(gam.groupby('gamma').agg(chi_min=('chi_mean','min'),chi_max=('chi_mean','max')).to_string())
        f.write('\n\n4. Near-threshold sensitivity completed.\n')
        f.write(near.groupby(['analysis','threshold_condition']).agg(chi_min=('chi_mean','min'),chi_max=('chi_mean','max'),valid_fraction=('valid_fraction','mean')).to_string())
        f.write('\n\n5. ACF censoring diagnostics\n')
        f.write(diag.groupby('analysis').agg(valid_fraction=('valid_fraction','mean'),censored_fraction=('censored_fraction','mean')).to_string())
        f.write('\n\nSuggested Methods sentence:\nRuns without a downward crossing of the autocorrelation function below 1/e were treated as right-censored observations. Valid fractions, censored fractions, and lower-bound χ estimates based on the maximum scanned lag were reported for each condition. To address whether the measured correlation lag merely reflected the imposed delay, T_corr/τ, k_corr/d_s, and T_corr − τ were also computed for each condition.\n')
    log(f'[Report] saved {path}',lf)

def main():
    global OUTPUT_DIR
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['smoke','full'],default='smoke'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--output-dir',default=str(OUTPUT_DIR)); args=ap.parse_args()
    OUTPUT_DIR=Path(args.output_dir).expanduser().resolve(); OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    lf=OUTPUT_DIR/'revision_run.log'; open(lf,'a').write('\n'+'='*80+f'\nNew run {now()}\n')
    t=time.time(); log(f'Starting mode={args.mode}, resume={args.resume}, output={OUTPUT_DIR}',lf)
    p=params(args.mode); json.dump({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items()},open(OUTPUT_DIR/'run_parameters.json','w'),indent=2)
    try:
        ext,mb,gam,near,diag=run_all(p,lf,resume=args.resume); figs(ext,mb,gam,near,diag,lf); report(p,ext,mb,gam,near,diag,lf)
        log(f'Completed successfully elapsed={time.time()-t:.1f}s',lf)
    except Exception as e:
        log(f'FATAL {e}',lf); traceback.print_exc(); sys.exit(1)
if __name__=='__main__': main()
