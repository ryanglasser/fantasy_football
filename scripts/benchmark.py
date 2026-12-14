"""Offline challenger benchmark. Does not alter the production predictor."""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import update as u

SEED=42
WINDOW=8
NAMES=['Baseline','MLP','CNN','GRU','Boosting']
torch.set_num_threads(2)

def sequences(h,d):
    # Chronological prior appearances only. Left-pad absent games with mask=0.
    raw=h.sort_values(['player_id','period'])
    g=raw.groupby('player_id',sort=False)
    steps=[]
    for lag in range(WINDOW,0,-1):
        prior=g[u.STATS].shift(lag).reindex(d.index)
        mask=prior.notna().any(axis=1).to_numpy(dtype=np.float32)
        arr=prior.fillna(0).to_numpy(dtype=np.float32)
        steps.append(np.column_stack([arr,mask]))
    return np.stack(steps,axis=1)

class Temporal(nn.Module):
    def __init__(self,kind,channels,context):
        super().__init__()
        self.kind=kind
        if kind=='CNN':
            self.encoder=nn.Sequential(nn.Conv1d(channels,16,3,padding=1),nn.ReLU(),
                                       nn.Conv1d(16,16,3,padding=1),nn.ReLU())
            dim=16*WINDOW
        else:
            self.encoder=nn.GRU(channels,24,batch_first=True)
            dim=24
        self.head=nn.Sequential(nn.Linear(dim+context,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,seq,context):
        if self.kind=='CNN':
            z=self.encoder(seq.transpose(1,2)).flatten(1)
        else:
            z=self.encoder(seq)[1][-1]
        return self.head(torch.cat([z,context],dim=1))

def temporal_predictions(kind,seq,x,y,train,others,epochs=18):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    # Fit all transforms using training examples only.
    mask=seq[:,:,-1:]; raw=seq[:,:,:-1]
    observed=raw[train][mask[train,: ,0]>0]
    scaler=StandardScaler().fit(observed)
    scaled=scaler.transform(raw.reshape(-1,raw.shape[-1])).reshape(raw.shape)
    seq=np.concatenate([scaled*mask,mask],axis=-1).astype(np.float32)
    x=StandardScaler().fit(x[train]).transform(x).astype(np.float32)
    yscale=StandardScaler().fit(y[train])
    yt=yscale.transform(y).astype(np.float32)
    st,xt,tt=map(torch.from_numpy,(seq,x,yt))
    model=Temporal(kind,seq.shape[-1],x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    model.train()
    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/256)))):
            opt.zero_grad()
            loss=nn.functional.smooth_l1_loss(model(st[ids],xt[ids]),tt[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    model.eval()
    with torch.no_grad():
        return [np.maximum(0,yscale.inverse_transform(model(st[ids],xt[ids]).numpy())) for ids in others]

def mae(y,p):
    return float(np.mean(np.abs(y-p)))

def score_candidates(v,t,yv,yt):
    # Learn combination weights on validation, never test.
    vals=np.array([mae(yv,v[k]) for k in NAMES])
    weights=1/np.maximum(vals,.1)**2
    weights/=weights.sum()
    v['Ensemble']=sum(w*v[k] for w,k in zip(weights,NAMES))
    t['Ensemble']=sum(w*t[k] for w,k in zip(weights,NAMES))
    val={k:mae(yv,p) for k,p in v.items()}
    test={k:mae(yt,p) for k,p in t.items()}
    incumbent=min(['Baseline','MLP'],key=val.get)
    selected=min(val,key=val.get)
    return {'validation_mae':{k:round(a,3) for k,a in val.items()},
            'test_mae':{k:round(a,3) for k,a in test.items()},
            'validation_winner':selected,'incumbent':incumbent,
            'test_improvement':round(test[incumbent]-test[selected],3),
            'ensemble_weights':{k:round(float(w),4) for k,w in zip(NAMES,weights)},
            'validation_samples':len(yv),'test_samples':len(yt)}

def benchmark(h,epochs=18):
    h=h.sort_values(['player_id','period']).reset_index(drop=True)
    d=u.historical_features(h)
    seq=sequences(h,d)
    periods=sorted(d.period.unique())
    if len(periods)<25:raise ValueError('Need at least 25 completed weeks')
    validation_start=periods[-16];test_start=periods[-8]
    out={'validation_start':int(validation_start),'test_start':int(test_start),
         'through':int(periods[-1]),'training_rows':int((d.period<validation_start).sum()),
         'positions':{},'generated':u.timestamp(),'status':'benchmark only; production unchanged',
         'sequence_games':WINDOW,'epochs':epochs,'features':len(u.FEATURES)}
    for pos in u.POS:
        ix=np.flatnonzero(d.position.to_numpy()==pos)
        p=d.iloc[ix]; s=seq[ix]
        x=p[u.FEATURES].to_numpy(dtype=np.float32); y=u.targets(p).astype(np.float32)
        train=np.flatnonzero(p.period.to_numpy()<validation_start)
        val=np.flatnonzero((p.period.to_numpy()>=validation_start)&(p.period.to_numpy()<test_start))
        test=np.flatnonzero(p.period.to_numpy()>=test_start)
        if min(len(train),len(val),len(test))<20:raise ValueError('Insufficient samples for '+pos)
        others=[val,test]
        preds={'Baseline':[np.maximum(0,u.baseline(p.iloc[ids])) for ids in others]}
        mlp=u.new_model().fit(p.iloc[train][u.FEATURES],y[train])
        preds['MLP']=[np.maximum(0,mlp.predict(p.iloc[ids][u.FEATURES])) for ids in others]
        for kind in ['CNN','GRU']:
            preds[kind]=temporal_predictions(kind,s,x,y,train,others,epochs)
        # Boosting uses both tabular context and flattened individual game history.
        bx=np.concatenate([x,s.reshape(len(s),-1)],axis=1)
        boost=[HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,early_stopping=False,random_state=SEED).fit(bx[train],y[train,i]) for i in range(3)]
        preds['Boosting']=[np.maximum(0,np.column_stack([m.predict(bx[ids]) for m in boost])) for ids in others]
        out['positions'][pos]={}
        for i,f in enumerate(u.FORMATS):
            v={k:a[0][:,i] for k,a in preds.items()};t={k:a[1][:,i] for k,a in preds.items()}
            out['positions'][pos][f]=score_candidates(v,t,y[val,i],y[test,i])
        print('Benchmark',pos,json.dumps(out['positions'][pos]),flush=True)
    return out

def smoke():
    # Assert target game and subsequent games never enter temporal inputs.
    h=pd.DataFrame([{'player_id':'A','period':202601+i,**{k:float(i+1) for k in u.STATS}} for i in range(10)])
    s=sequences(h,h)
    assert s[0,:,-1].sum()==0 and s[1,-1,0]==1 and s[9,-1,0]==9 and s[9,0,0]==2
    rng=np.random.default_rng(7); seq=rng.normal(size=(40,WINDOW,15)).astype(np.float32);seq[:,:,-1]=1
    x=rng.normal(size=(40,46)).astype(np.float32); y=rng.normal(size=(40,3)).astype(np.float32)
    for k in ['CNN','GRU']:
        pred=temporal_predictions(k,seq,x,y,np.arange(30),[np.arange(30,40)],epochs=1)[0]
        assert pred.shape==(10,3) and np.isfinite(pred).all()
    print('Benchmark smoke passed',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:smoke();return
    site=u.SITE/'data.json'
    data=json.loads(site.read_text())
    h=pd.read_parquet(u.STATE/'history.parquet')
    if data.get('week'):h=h[h.period<data['season']*100+data['week']]
    report=benchmark(h)
    u.write_json(u.STATE/'benchmark.json',report)
    data['benchmark']=report;u.write_json(site,data)
    print('Benchmark complete; production models unchanged',flush=True)
if __name__=='__main__':main()
