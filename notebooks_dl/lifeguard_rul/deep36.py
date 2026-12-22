"""Matched 2 V discharge extension and disagreement sensitivity."""
import pandas as pd
import numpy as np
from . import voltage36 as v
from .jackknife34 import OUT


def run(data=None):
    x,train,compatible=v.extract(deep=True) if data is None else data
    q=pd.read_csv(OUT/'stability_predictions.csv')
    delta=q.seed_mean-q.late_gate
    methods=['late_gate','seed_mean']
    for k in (1,2):
        name=f'attenuated{k}'
        q[name]=q.late_gate+delta*abs(delta)/(abs(delta)+k*q.seed_sd+1e-8)
        methods.append(name)
    for omit,name in [(None,'joint'),(0,'potential'),(1,'capacity')]:
        features={k:f.copy() for k,f in x.items()}
        if omit is not None:
            for f in features.values():
                f[omit::2]=0.
        updates=[]
        for seed in range(36,46):
            pred=v.evaluate((features,train,compatible),seed)
            pd.testing.assert_frame_equal(q[['cell_id','cycle']],pred[['cell_id','cycle']])
            updates.append(pred.weighted-pred.late_gate)
        shift=np.mean(updates,axis=0)
        assert not np.any((abs(shift)>1e-6)&(abs(delta)>1e-6))
        q[name]=q.seed_mean+shift
        methods.append(name)
    valid=q[q.truth>0]
    assert len(valid)==796
    scores,_=v.b.score(valid,methods)
    print(scores.query("window=='rolling'")[['model','mae','maximum']])
    q.to_csv(OUT/'deep_predictions.csv',index=False)
    scores.to_csv(OUT/'deep_metrics.csv',index=False)


if __name__=='__main__':
    run()
