"""Offline, fold-local evaluation from the team's anonymized paired observations."""
import argparse
import csv
from itertools import combinations, permutations
import json
from pathlib import Path
import time
import numpy as np
import router as st
from router import CONFIGS, LAMBDAS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FULL = 'struct-lognormal'
GROUP = 'group-rule'
NO_PC = 'ablation-no-pc1'
INDEP = 'ablation-no-pooling'
DUAN = 'ablation-no-sigma2'
L = np.array(LAMBDAS)
def read(name):
    return json.loads((DATA / name).read_text(encoding='utf8'))

def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def put(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def fmt(x):
    return f'{float(x):.8f}'

def diagnostics(z, y, alpha):
    """Fixed outer transform. Refit intercept and slope on n-1 rows for every alpha."""
    z = z-z.mean()
    y = y-y.mean()
    a = np.r_[np.inf, st.ALPHAS]
    b = (z@y)/(z@z+a)
    err = y[:,None]-z[:,None]*b
    leverage = z[:,None]**2/(z@z+a)
    loo = err/(1-1/len(y)-leverage)
    ref = np.empty_like(loo)
    for i in range(len(y)):
        u = np.delete(z,i)
        v = np.delete(y,i)
        s = u-u.mean()
        coef = (s@(v-v.mean()))/(s@s+a)
        ref[i] = y[i]-v.mean()-coef*(z[i]-u.mean())
    assert a[np.argmin(np.mean(loo**2,axis=0))] == alpha == a[np.argmin(np.mean(ref**2,axis=0))]
    return float(np.max(np.abs(ref-loo)))

def intervals(model):
    """Upper envelope of Q_j - rho A_j where A_j is in USD and rho in 1/USD."""
    A=np.exp(model['cfg_log_mu']+model['ridge_intercept']+model['sigma2']/2)
    Q=model['q_mean']
    breaks={0.0}
    for i,j in combinations(range(4),2):
        if A[i] != A[j]:
            r=float((Q[i]-Q[j])/(A[i]-A[j]))
            if r>0: breaks.add(r)
    b=sorted(breaks)
    active=[]
    for left,right in zip(b,b[1:]+[2*b[-1]+1]):
        k=int(np.argmax(Q-0.5*(left+right)*A))
        if not active or active[-1]['config']!=CONFIGS[k]:
            active.append({'from_rho':left,'config':CONFIGS[k]})
    return {'base_usd':A.tolist(),'quality':Q.tolist(),'at_zero':CONFIGS[int(Q.argmax())],
            'open_intervals':active}

def verify_spending(out,lookup):
    """Recover all 250 main and 48 held-out fees from separate model token ledgers."""
    rates=read("provenance.json")["nanodollars_per_token"]
    expected={k:int(v["cost_nano_usd"]) for k,v in lookup.items()}
    plans={r["task"]:round(r["planner_cost"]*1e9) for r in read("tasks.json")+read("heldout.json")}
    for r in read("heldout.json"):
        expected.update({(r["task"],cfg):round(c*1e9) for cfg,c in zip(CONFIGS,r["cost"])})
    rows={k:dict(plan=0,gpt=0,flash=0) for k in expected}
    with (DATA/"token_usage.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            part=rows[r["task"],r["config"]]
            unit=rates[r["model"]]
            fee=sum(int(r[k])*unit[k] for k in unit)
            part["gpt" if r["model"]=="gpt-6.1-sol" else "flash"]+=fee
            if r["phase"]=="plan":part["plan"]+=fee
    outrows=[]
    for (task,cfg),cost in sorted(expected.items()):
        parts=rows[task,cfg]
        assert parts["plan"]==plans[task] and parts["gpt"]+parts["flash"]==cost,(task,cfg,cost,parts)
        outrows.append(dict(task=task,config=cfg,plan_included=parts["plan"],gpt=parts["gpt"],flash=parts["flash"],total_nano_usd=cost))
    table(out/"cost_check.csv",outrows)
    print("Token-based costs verified:",len(outrows))

def validate_data(out):
    data=read('tasks.json')
    with (DATA/'observations.csv').open(encoding='utf8') as f:
        observed=list(csv.DictReader(f))
    lookup={(r['task'],r['config']):r for r in observed}
    assert len(data)==50 and len(lookup)==len(observed)==250
    assert len({r['group'] for r in data})==50
    assert len(set(read('provenance.json')['id'].values()))==62
    for r in data:
        cells=[lookup[r['task'],k] for k in CONFIGS]
        assert r['quality']==[int(i['passed']) for i in cells]
        assert np.allclose(r['cost'],[int(i['cost_nano_usd'])/1e9 for i in cells],rtol=0,atol=1e-12)
        r['exec_cost']=np.asarray(r['cost'])-r['planner_cost']
        assert r['exec_cost'].min()>1e-6
    rec=[]
    for cfg in (*CONFIGS,'R0'):
        for tr in ('hle','appworld'):
            sel=[r for r in observed if r['track']==tr and r['config']==cfg]
            cost=sum(int(r['cost_nano_usd']) for r in sel)
            rec.append(dict(config=cfg,track=tr,n=len(sel),passed=sum(int(r['passed']) for r in sel),
                     mean_cost_cent=fmt(cost/len(sel)/1e7),total_usd=fmt(cost/1e9),
                     median_recorded_s=round(float(np.median([float(r['seconds']) for r in sel])),3)))
    table(out/'observed.csv',rec)
    review=read('reviews.json')
    assert len({(r['task'],r['configuration']) for r in review})==32
    for r in review:
        assert int(lookup[r['task'],r['configuration']]['passed'])==r['historical_passed']
    failed=[r for r in review if not r['draft_passed']]
    won=[r for r in failed if r['historical_passed']]
    assert not any(r['unassisted_retry_passed'] for r in failed)
    assert all(r['unassisted_retry_passed'] and r['historical_passed'] for r in review if r['draft_passed'])
    stats={'cases':len(review),'failed':len(failed),'restored':len(won),
           'distinct_recovered':len({r['task'] for r in won}),
           'empty_failed':sum(not r['draft_has_visible_output'] for r in failed),
           'empty_recovered':sum(not r['draft_has_visible_output'] for r in won),
           'group_exact_p':2.0**(1-len({r['task'] for r in won})),
           'draft_exact_p':2.0**(1-len(won)),
           'n_length':{j:sum(r['config']==j and r['track']=='hle' and r['stop']=='length' for r in observed) for j in (*CONFIGS,'R0')}}
    for col in review[0]:
        if col.endswith('nanodollars'): stats[col]=sum(r[col] for r in review)
    put(out/'review.json',stats)
    return data

def evaluate(ex,out):
    cost=np.array([e['cost'] for e in ex])
    q=np.array([e['quality'] for e in ex])
    tr=np.array([e['track'] for e in ex])
    p=np.array([e['planner_cost'] for e in ex])
    record, validation, mixed, mixed_tk, actions = [],[],[],[],[]
    errors=[]; swaps=[]; hindsight=[]; backup=[]
    for seed in range(42,62):
        ev=st.evaluate_seed(ex,seed)
        folds=ev['assignment']
        u=ev['util_all']
        oof_nopc=np.zeros_like(cost)
        # Original talk, backup page 5. DP exact only for fees rounded to $0.001.
        for name,qq,cc in [("category",ev["oof_q"],ev["oof_c_const"]),
                           ("structured",ev["oof_q"],ev["oof_c_ln"]),("oracle",q,cost)]:
            choice=st.solve_mckp_exact(qq,cc,3.35)
            sel=np.arange(len(ex)),choice
            spend=float(cost[sel].sum())
            rounded=int(np.rint(cc[sel]*1000).sum())
            assert rounded<=3350
            backup.append(dict(seed=seed,rule=name,passed=int(q[sel].sum()),measured_usd=fmt(spend),
                               predicted_usd=fmt(cc[sel].sum()),grid_units=rounded,overrun=int(spend>3.35)))
        # Diagnostics only: score counterfactual choices with hindsight, never train on them.
        sc=ev["fold_scales"][:,None]
        for name,qq,cc in (("deployable",ev["oof_q"],ev["oof_c_ln"]),
                           ("known_cost",ev["oof_q"],cost),
                           ("known_outcome",q,ev["oof_c_ln"]),
                           ("oracle",q,cost)):
            choice=(qq[:,None,:]-L[None,:,None]*(cc/sc)[:,None,:]).argmax(-1)
            if name=="deployable": assert np.array_equal(choice,ev["ln_picks"])
            ix=np.arange(len(ex))
            for h,l in enumerate(L):
                sel=choice[:,h]
                score=u[ix,h,sel]
                if name=="oracle": assert np.allclose(score,u[:,h].max(-1))
                hindsight.append(dict(seed=seed,scenario=name,weight=l,mean_u=fmt(score.mean()),
                    passed=int(q[ix,sel].sum()),cost_usd=fmt(cost[ix,sel].sum())))
        pick={k:np.full((50,7),i) for i,k in enumerate(CONFIGS)}
        pick.update({GROUP:ev['gr_picks'],FULL:ev['ln_picks']})
        for k in [NO_PC,INDEP,DUAN,'train-best']:pick[k]=np.full((50,7),-1)
        shuffle=np.zeros((50,7,4))
        n_mixed=np.zeros(7,dtype=int)
        n_mixed_tk={'hle':np.zeros(7,dtype=int),'appworld':np.zeros(7,dtype=int)}
        for f in range(5):
            train=folds!=f
            scale=np.median(cost[train])
            assert len(cost[train])==40 and np.all(ev['fold_scales'][~train]==scale)
            pick['train-best'][~train]=(q[train].mean(0)-L[:,None]*cost[train].mean(0)/scale).argmax(1)
            for t in ['hle','appworld']:
                a=np.where(train&(tr==t))[0]
                b=np.where(~train&(tr==t))[0]
                assert len(a)==20 and len(b)==5
                x=np.array([ex[i]['fvec'] for i in a])
                y=np.log(cost[a]-p[a,None])
                xte=np.array([ex[i]['fvec'] for i in b])
                model=st.fit_track_model(x,q[a],np.exp(y))
                z=(x-model['feat_mean'])/model['feat_std']@model['pc1']
                zte=(xte-model['feat_mean'])/model['feat_std']@model['pc1']
                beta=model['ridge_coef'][0]
                err=diagnostics(z,y.mean(1),model['ridge_alpha'])
                validation.append(dict(seed=seed,fold=f,track=t,alpha=model['ridge_alpha'],beta=beta,max_loo_abs=err))
                Q,est=st.fit_and_predict_variants(x,q[a],cost[a]-p[a,None],xte,p[b])
                oof_nopc[b]=est[NO_PC]
                for k,c in est.items():
                    j=(Q[:,None,:]-L[None,:,None]*c[:,None,:]/scale).argmax(2)
                    if k==FULL:
                        assert np.array_equal(pick[k][b],j)
                    else:pick[k][b]=j
                # Independent route check by removing common planning cost and pooling the scale.
                A=np.array(intervals(model)['base_usd'])
                rho=L[None,:]*np.exp(beta*zte[:,None])/scale
                assert np.array_equal((Q[:,None,:]-rho[:,:,None]*A).argmax(-1),pick[FULL][b])
                for h in range(7):
                    slots=pick[FULL][b,h]
                    is_mix=len(set(slots))>1
                    n_mixed[h]+=is_mix
                    n_mixed_tk[t][h]+=is_mix
                    perm=np.array(list(set(permutations(slots))))
                    freq=np.eye(4)[perm].mean(0)
                    assert np.allclose(freq,np.bincount(slots,minlength=4)/5)
                    shuffle[b,h]=freq
        for t in ('hle','appworld'):
            ids=tr==t
            errors.append(dict(seed=seed,track=t,
                category_cent=fmt(np.abs(cost[ids]-ev["oof_c_const"][ids]).mean()*100),
                nopc1_cent=fmt(np.abs(cost[ids]-oof_nopc[ids]).mean()*100),
                model_cent=fmt(np.abs(cost[ids]-ev["oof_c_ln"][ids]).mean()*100)))
        for h,l in enumerate(L):
            j=pick[FULL][:,h]
            for i,e in enumerate(ex):
                actions.append(dict(seed=seed,fold=int(folds[i]),task=e['task'],weight=l,scale=ev['fold_scales'][i],
                     choice=CONFIGS[j[i]],group_rule=CONFIGS[pick[GROUP][i,h]],train_best=CONFIGS[pick['train-best'][i,h]],
                     observed_q=q[i,j[i]],observed_usd=cost[i,j[i]],observed_u=u[i,h,j[i]]))
            w=shuffle[:,h]
            swaps.append({k:int(np.sum(v[:,h]!=j)) for k,v in pick.items()} |
                         {'shuffled':float((1-w[np.arange(len(j)),j]).sum())})
            mixed.append([seed,l,n_mixed[h],(q*w).sum()*2,(cost*w).sum(),(u[:,h]*w).sum()/50])
            for t in ('hle','appworld'):
                ids=np.flatnonzero(tr==t)
                mixed_tk.append((seed,t,l,int(n_mixed_tk[t][h]),float((u[ids,h]*w[ids]).sum()/len(ids))))
            for k,choices in pick.items():
                assert choices.min()>=0
                for t in ['all','hle','appworld']:
                    ids=np.arange(50) if t=='all' else np.flatnonzero(tr==t)
                    act=choices[ids,h]
                    stats=[q[ids,act].mean()*100,cost[ids,act].sum(),u[ids,h,act].mean(),
                           *np.bincount(act,minlength=4),np.sum(act!=pick[GROUP][ids,h])]
                    record.append((seed,t,k,h,stats))
    table(out/'actions.csv',actions)
    table(out/'mae.csv',errors)
    table(out/'backup_dp.csv',backup)
    table(out/'hindsight.csv',hindsight)
    table(out/'loocv.csv',validation)
    values={(t,k,h):np.array([v for s,tt,kk,hh,v in record if (tt,kk,hh)==(t,k,h)]) for t in ['all','hle','appworld'] for k in pick for h in range(7)}
    summary=[]
    for (t,k,h),v in values.items():
        m=v.mean(0);sd=v.std(0)
        summary.append(dict(track=t,method=k,lambda_value=L[h],mean_pass_pct=fmt(m[0]),sd_pass_pp=fmt(sd[0]),
            mean_total_usd=fmt(m[1]),sd_total_usd=fmt(sd[1]),mean_u=fmt(m[2]),sd_u=fmt(sd[2]),
            **{'mean_count_'+cfg:fmt(m[3+i]) for i,cfg in enumerate(CONFIGS)},mean_count_diff_group=fmt(m[-1])))
    table(out/'cv50.csv',summary)
    paired=[];perms=[]
    for k in [GROUP,NO_PC,INDEP,DUAN,'C1','C2','train-best','shuffled']:
        deltas=[]; changed=[]
        for h,l in enumerate(L):
            ours=values['all',FULL,h][:,:3]
            if k=='shuffled':
                mm=np.array([r for r in mixed if r[1]==l])
                other=mm[:,3:]
                perms.append(dict(weight=l,mixed=int(mm[:,2].sum()),pass_pct=other[:,0].mean(),
                         total_usd=other[:,1].mean(),mean_u=other[:,2].mean()))
            else:other=values['all',k,h][:,:3]
            deltas.append(ours-other)
            changed.append(np.mean([r[k] for r in swaps[h::len(L)]]))
        for h,l in enumerate([*L,'mean7']):
            v=deltas[h] if h<7 else np.array(deltas).mean(0)
            wins=int((v[:,2]>1e-7).sum());losses=int((v[:,2]<-1e-7).sum())
            paired.append(dict(full_minus=k,lambda_value=l,mean_delta_u=fmt(v[:,2].mean()),sd_delta_u=fmt(v[:,2].std()),
                delta_pass_pp=fmt(v[:,0].mean()),delta_total_usd=fmt(v[:,1].mean()),mean_changes_per50=fmt(changed[h] if h<7 else np.mean(changed)),wins=wins,ties=20-wins-losses,losses=losses))
    table(out/'paired.csv',paired)
    table(out/'random.csv',perms)
    perms_tk=[]
    for t in ('hle','appworld'):
        for h,l in enumerate(L):
            sub=[r for r in mixed_tk if r[1]==t and r[2]==l]
            rand_u=np.array([r[4] for r in sub])
            full_u=values[t,FULL,h][:,2]
            diff=full_u-rand_u
            wins=int((diff>1e-7).sum());losses=int((diff<-1e-7).sum())
            perms_tk.append(dict(track=t,weight=l,mixed=sum(r[3] for r in sub),
                full_u=fmt(full_u.mean()),random_u=fmt(rand_u.mean()),
                delta_u=fmt(diff.mean()),sd_delta_u=fmt(diff.std()),
                wins=wins,ties=20-wins-losses,losses=losses))
    table(out/'random_by_track.csv',perms_tk)
    score=[]
    for k in pick:
        v=np.array([values['all',k,h][:,2] for h in range(7)]).mean(0)
        score.append(dict(strategy=k,mean=v.mean(),sd=v.std(),seed42=v[0]))
    table(out/'aggregate.csv',score)
    print('fold fits',len(validation),'maximum LOO residual discrepancy',max(r['max_loo_abs'] for r in validation))
    print('paired differences',[(r['full_minus'],r['mean_delta_u'],r['wins']) for r in paired if r['lambda_value']=='mean7'])

def freeze(ex,out):
    tr=np.array([e['track'] for e in ex])
    cost=np.array([e['cost'] for e in ex])
    xcost=np.array([e['exec_cost'] for e in ex])
    q=np.array([e['quality'] for e in ex])
    models={}; regions={}
    for t,fields in [('hle',st.HLE_FEATURE_NAMES),('appworld',st.APPWORLD_FEATURE_NAMES)]:
        x=np.array([e['fvec'] for e in ex if e['track']==t])
        model=st.fit_track_model(x,q[tr==t],xcost[tr==t])
        regions[t]=intervals(model)
        params={'feature_names':list(fields)}
        for k,code in [('feature_mean','feat_mean'),('feature_std','feat_std'),('pc1_weights','pc1')]:
            params[k]=model[code].round(6).tolist()
        for k,code in [('quality_mean_by_config','q_mean'),('log_exec_offset_by_config','cfg_log_mu'),('log_exec_sigma2_by_config','sigma2')]:
            params[k]=dict(zip(CONFIGS,model[code].round(6).tolist()))
        params['shared_complexity_slope']=round(float(model['ridge_coef'][0]),6)
        params['shared_complexity_intercept']=round(float(model['ridge_intercept']),6)
        params['loocv_ridge_alpha']=round(float(model['ridge_alpha']),4)
        models[t]=params
    scale=round(float(np.median(cost)),6)
    put(out/'structured-router-model.json',dict(model_type='structured_lognormal_utility_router',configurations=list(CONFIGS),
                                                  global_cost_scale_median_usd=scale,tracks=models))
    put(out/'switches.json',regions)
    # No held-out outcome is used before freezing the model.
    items=read('heldout.json')
    par=models['hle']
    X=np.array([e['fvec'] for e in items])
    z=((X-par['feature_mean'])/par['feature_std'])@par['pc1_weights']
    a=np.exp([par['log_exec_offset_by_config'][k]+par['shared_complexity_intercept']+.5*par['log_exec_sigma2_by_config'][k] for k in CONFIGS])
    pred=np.array([e['planner_cost'] for e in items])[:,None]+np.outer(np.exp(z*par['shared_complexity_slope']),a)
    Q=np.array(list(par['quality_mean_by_config'].values()))
    group_cost=cost[tr=='hle'].mean(0)
    group=int(np.argmax(Q-group_cost/scale))
    full=np.argmax(Q-pred/scale,axis=1)
    n=len(items)
    assert n==12 and group==0 and set(full)=={0,2}
    C=np.array([e['cost'] for e in items])
    Y=np.array([e['quality'] for e in items])
    table(out/'heldout-lambda1.csv',[dict(index=i+1,z=round(z[i],6),group=CONFIGS[group],full=CONFIGS[j],
        threshold_cent=fmt((Q[2]-Q[0])*scale*100),extra_pred_cent=fmt((pred[i,2]-pred[i,0])*100),
        extra_obs_cent=fmt((C[i,2]-C[i,0])*100),**{'passed_'+cfg:int(Y[i,k]) for k,cfg in enumerate(CONFIGS)},
        pass_full=int(Y[i,j]),pass_group=int(Y[i,group]),cost_full_usd=fmt(C[i,j]),cost_group_usd=fmt(C[i,group]),cost_C2_usd=fmt(C[i,2]))
        for i,j in enumerate(full)])
    report={'mae_model_cent':float(abs(pred-C).mean()*100),'mae_category_cent':float(abs(group_cost-C).mean()*100)}
    for label in ['recorded','only_Q11_C0_accepted']:
        y=Y.copy()
        if label!='recorded':y[10,0]=1
        def value(j):
            passed=y[np.arange(n),j].sum()
            total=C[np.arange(n),j].sum()
            return np.array([passed,total,(passed-total/scale)/n])
        control=np.array([value(np.where(np.isin(np.arange(n),ids),2,0))
                          for ids in combinations(range(n),int(sum(full==2)))])
        report[label]={'group':value(group).tolist(),'full':value(full).tolist(),'fixed_c2':value(2).tolist(),
            'random':control.mean(0).tolist(),'at_least_full':int(sum(control[:,2]>=value(full)[2]-1e-12)),'permutations':len(control)}
    put(out/'sensitivity.json',report)
    print('HLE holdout',report)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reproduced')
    out=parser.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    examples=validate_data(out)
    evaluate(examples,out)
    freeze(examples,out)
    with (DATA/"observations.csv").open(encoding="utf8") as f:
        verify_spending(out,{(r["task"],r["config"]):r for r in csv.DictReader(f)})
    print('Elapsed seconds',round(time.perf_counter()-start,2))
