from pathlib import Path
import numpy as np
import pandas as pd
import argparse
from histocc.confidence import fit_confidence, sigmoid

parser = argparse.ArgumentParser(description='Refit top-score calibration on the paired names_v1 evaluation')
parser.add_argument('src', type=Path)
src = parser.parse_args().src
base=src/'refit'
base.mkdir(exist_ok=True)
checkpoints=['best_val_180k','last_200k']
splits=['cal_non_scheme','val_non_scheme']
t=pd.read_csv(src/'results/comparison/compare_calibration_transfer.csv')
def logit(x):
    x = np.clip(x,1e-7,1-1e-7)
    return np.log(x/(1-x))

def scores(x,y):
 bin_no=np.minimum((10*x).astype(int),9)
 return np.abs(np.bincount(bin_no,weights=x-y)).sum()/len(y),np.mean((x-y)**2)
def extract(p):
 z=np.load(p,allow_pickle=False)
 y=z['y'];pred=z['pred']
 return z['p'][:,0].astype(float),(z['rank'][:,:1]==y).any(1)*1.,(np.sort(y,1)==np.sort(pred,1)).all(1),z['groups'],y
yy=[]
for ck in checkpoints:
 data=[extract(src/'arrays'/f'{ck}_{sp}.npz') for sp in splits]
 yy.append(data[1])
 for i in (0,1):
  fit,target=data[i],data[1-i]
  x,y=fit[:2]
  b=fit_confidence(np.column_stack([np.ones(len(x)),logit(x)]),y)
  x,y=target[:2]
  prob=sigmoid(b[0]+b[1]*logit(x))
  e,br=scores(x,y)
  ee,bb=scores(prob,y)
  m=(t['Checkpoint']==ck)&(t['Fit split']==splits[i])
  assert m.sum()==4 and abs(e-t.loc[m,'Raw top1 ECE'].iloc[0])<.0001
  t.loc[m,['Platt intercept','Platt slope','Transferred top1 ECE','Transferred top1 Brier']]=[*b,ee,bb]
  print(ck,splits[i],b,e,ee,br,bb)
t.to_csv(base/'compare_calibration_transfer.csv',index=False)
assert np.array_equal(yy[0][-1],yy[1][-1]) and np.array_equal(yy[0][3],yy[1][3])
d=yy[0][2].astype(int)-yy[1][2]
g=yy[0][3]
se=np.linalg.norm(np.bincount(g,weights=d-d.mean()))/len(d)
print('180k only, 200k only, delta, approximate cluster 95% CI',sum(d==1),sum(d==-1),d.mean(),d.mean()+np.array([-1.96,1.96])*se)
