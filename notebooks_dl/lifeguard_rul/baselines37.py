"""Reference-only feature scaling and direct remaining-life regression."""
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

SIGNALS=['observed_soh_pct','v0','v_end','rest299','dc390','dc350','qcv','tcv','dc310']
MODELS=['Linear regression','XGBoost','LSTM','GRU','Transformer']


def sequence(g,t):
    # Six ordered patches spanning formation to the latest completed cycle.
    prefix=g[g.raw_cycle<t]
    if len(prefix)<36:
        raise ValueError('Too few observations')
    patches=np.array_split(prefix[SIGNALS].to_numpy(),6)
    x=np.stack([np.median(p,axis=0) for p in patches])
    age=np.full((6,1),t)
    fade=(x[0,0]-x[-1,0])/t
    return np.column_stack([x,x-x[0],age,np.full(6,fade)])


class Network(nn.Module):
    def __init__(self,name,width):
        super().__init__()
        self.transform=name=='Transformer'
        if self.transform:
            self.project=nn.Linear(width,16)
            self.position=nn.Parameter(.05*torch.randn(1,6,16))
            self.body=nn.TransformerEncoderLayer(16,4,32,dropout=.1,batch_first=True,activation='gelu')
        else:
            self.body=getattr(nn,name)(width,16,batch_first=True)
        self.head=nn.Linear(16,1)

    def forward(self,x):
        h=self.body(self.project(x)+self.position) if self.transform else self.body(x)[0]
        return self.head(h[:,-1]).flatten()


def predict(x,y,test,weights):
    # Estimate EOL and subtract issue age for all five models.
    age=test[:,0,-2]
    life=y+x[:,0,-2]
    center=x.mean((0,1))
    scale=x.std((0,1))
    scale[scale<1e-7]=1.
    a,z=[np.clip((v-center)/scale,-6,6) for v in (x,test)]
    # Compact linear model for small three-cell calibration sets.
    def design(v):
        return np.column_stack([v[:,0,0],v[:,-1,:9],v[:,-1,-2:],v[:,-1,15]])
    lin=LinearRegression().fit(design(a),life,sample_weight=weights)
    tree=XGBRegressor(n_jobs=1,n_estimators=100,max_depth=3,learning_rate=.05,
                      random_state=37,objective='reg:squarederror')
    tree.fit(a.reshape(len(a),-1),life,sample_weight=weights)
    predictions=[lin.predict(design(z)),tree.predict(z.reshape(len(z),-1))]
    mean=life.mean()
    std=max(life.std(),1.)
    x1,y1,z1,w=[torch.tensor(v,dtype=torch.float32) for v in (a,(life-mean)/std,z,weights)]
    with torch.random.fork_rng(devices=[]):
        for name in MODELS[2:]:
            torch.manual_seed(37)
            model=Network(name,a.shape[-1])
            opt=torch.optim.AdamW(model.parameters(),lr=.005)
            for _ in range(75):
                opt.zero_grad()
                loss=(w*nn.functional.smooth_l1_loss(model(x1),y1,reduction='none')).mean()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                predictions.append(model(z1).numpy()*std+mean)
    return {k:np.maximum(v-age,0) for k,v in zip(MODELS,predictions)}
