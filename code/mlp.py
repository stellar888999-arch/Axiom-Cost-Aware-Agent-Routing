"""Matched-initialization baselines on the supplied document counts and plan structure."""
import numpy as np
import torch
from torch import nn
from router import CONFIGS, LAMBDAS, make_grouped_folds
from pathlib import Path
import json, csv, time

def features(counts, structure, idf):
    text = np.log1p(counts) * idf
    text /= np.maximum(1, np.linalg.norm(text, axis=1, keepdims=True))
    return np.column_stack([text, structure])


def labels(utility, cost):
    # Maximize utility, then prefer lower observed cost at a tie (including lambda=0).
    tied = np.isclose(utility, utility.max(axis=-1, keepdims=True), rtol=0, atol=1e-10)
    return np.argmin(np.where(tied, cost[:, None, :], np.inf), axis=-1)


def with_preferences(values, preferences):
    return np.column_stack([np.repeat(values, len(preferences), axis=0),
                            np.tile(preferences, len(values))]).astype(np.float32)


def fit(values, target, preferences, *, utility=None, linear=False):
    inputs = values.shape[1] + 1
    model = (nn.Linear(inputs, len(CONFIGS)) if linear else
             nn.Sequential(nn.Linear(inputs, 16), nn.Tanh(), nn.Linear(16, len(CONFIGS))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.02)
    x = torch.from_numpy(with_preferences(values, preferences))
    y = torch.from_numpy(target.ravel()).long()
    regret = None
    if utility is not None:
        regret = utility.max(axis=-1, keepdims=True) - utility
        regret = torch.tensor(regret.reshape(-1, len(CONFIGS)), dtype=torch.float32)
    for _ in range(120):
        optimizer.zero_grad()
        logits = model(x)
        loss = (nn.functional.cross_entropy(logits, y) if regret is None else
                (logits.softmax(dim=-1) * regret).sum(dim=-1).mean())
        loss.backward()
        optimizer.step()
    return model


def run():
    import argparse
    root=Path(__file__).resolve().parents[1]
    arg=argparse.ArgumentParser()
    arg.add_argument('--output', type=Path, default=root/'reproduced')
    out=arg.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    src=root/'data'
    tasks=json.loads((src/'tasks.json').read_text(encoding='utf8'))
    X=json.loads((src/'features_mlp.json').read_text(encoding='utf8'))
    assert [x["task"] for x in X] == [x["task"] for x in tasks]
    counts=np.array([x["counts"] for x in X],dtype=float)
    structure=np.array([x["structure"] for x in X])
    c=np.array([t['cost'] for t in tasks])
    q=np.array([t['quality'] for t in tasks])
    pref=np.array(LAMBDAS)
    torch.set_num_threads(1)
    start=time.perf_counter()
    records=[]
    for seed in range(42,52):
        # Fold split stays fixed. Only parameter initialization varies.
        torch.manual_seed(seed)
        idx=make_grouped_folds(tasks,5,42)
        scores=np.zeros((len(tasks),len(pref),2))
        for fold in range(5):
            tr=idx!=fold
            te=~tr
            idf=np.log((1+tr.sum())/(1+(counts[tr]>0).sum(0)))+1
            encoding=features(counts,structure,idf)
            u=q[:,None,:]-pref[None,:,None]*c[:,None,:]/np.median(c[tr])
            target=labels(u[tr],c[tr])
            initial=torch.random.get_rng_state()
            ce=fit(encoding[tr],target,pref)
            with torch.random.fork_rng(devices=[]):
                torch.random.set_rng_state(initial)
                regret=fit(encoding[tr],target,pref,utility=u[tr])
            with torch.no_grad():
                values=torch.from_numpy(with_preferences(encoding[te],pref))
                for k,model in enumerate([ce,regret]):
                    a=model(values).argmax(1).numpy().reshape(-1,len(pref))
                    scores[te,:,k]=np.take_along_axis(u[te],a[...,None],2)[...,0]
        records.append([seed,*scores.mean((0,1))])
    with (out/'mlp.csv').open('w',newline='',encoding='utf8') as file:
        writer=csv.writer(file)
        writer.writerow(['init_seed','cross_entropy','expected_regret'])
        writer.writerows(records)
    data=np.array(records)[:,1:]
    print('Seed 42, mean, population SD, max, seconds',data[0],data.mean(0),data.std(0),data.max(0),time.perf_counter()-start)

if __name__=='__main__':
    run()
