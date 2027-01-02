"""Evaluate numeric arrays exported by audit_pst2_checkpoint.py. Requires numpy and pandas."""
from pathlib import Path
import argparse, zipfile
import numpy as np
import pandas as pd
from histocc.confidence import fit_confidence
a=argparse.ArgumentParser(description=__doc__)
a.add_argument('archive')
a.add_argument('directory', type=Path)
args=a.parse_args()
out=args.directory
out.mkdir(exist_ok=True, parents=True)
z=np.load(args.archive,allow_pickle=False)
y,pred,p,rank,groups,lang,freq=[z[k] for k in ('y','pred','p','rank','groups','lang','freq')]
N=len(y)
split=str(z['split']) if 'split' in z else 'val'
if split not in ('val','cal'):
    raise ValueError('Use validation or dedicated calibration rows only')
assert y.shape==pred.shape==(N,5) and np.isfinite(p).all()
n=(y>=0).sum(1)
assert n.min()>0
g=np.arange(5)
hits=(rank[:,:5,None]==y[:,None,:]).any(2)
seq_hits=(y[:,:,None]==pred[:,None,:]).any(2)&(y>=0)
K=(pred>=0).sum(1)
seq=(seq_hits.sum(1)==n)&(K==n)

h=hits[:,0].astype(float)
cum=np.column_stack([np.zeros(N,int),hits.cumsum(1)])
ar=np.arange(N)
def exact(k):
    return (k==n)&(cum[ar,k]==n)
def choose(t,force=False):
    return np.maximum(int(force),(p[:,:5]>=t).sum(1))
def stats(k):
    tp=cum[ar,k]
    return [exact(k).mean(),exact(k)[n==1].mean(),exact(k)[n>1].mean(),
        (k==0).mean(),k.mean(),tp.sum()/max(1,k.sum()),tp.sum()/n.sum(),2*tp.sum()/(n.sum()+k.sum())]
base=choose(.50)
assert (p[:,:-1]>=p[:,1:]).all()
tables={}
def save(name,rows,cols):
    t=pd.DataFrame(rows,columns=cols)
    tables[name]=t
    t.to_csv(out/(name+'.csv'),index=False,float_format='%.7f')
    return t
def logit(x):
    x=np.clip(x.astype(float),1e-7,1-1e-7)
    return np.log(x/(1-x))
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))
def platt(conf,truth,train,*,parameters=False):
    x=np.column_stack([np.ones(N),logit(conf)])
    b=fit_confidence(x[train],truth[train])
    return b if parameters else sigmoid(x@b)
rng=np.random.default_rng(42)
fold=(rng.permutation(groups.max()+1)%5)[groups]
grid=np.arange(1,96)/100
oof=np.zeros((2,N),int)
cal=np.zeros(N)
folds=[]
for f in range(5):
    test=fold==f
    train=~test
    cal[test]=platt(p[:,0],h,train)[test]
    for force in (0,1):
        scores=np.array([exact(choose(t,force))[train].mean() for t in grid])
        t=grid[scores.argmax()]
        k=choose(t,force)
        oof[force,test]=k[test]
        folds.append([f+1,force,test.sum(),t,scores.max(),exact(k)[test].mean()])
save('folds',folds,['Fold','Require first','Held rows','Cutoff','Fit exact','Held exact'])
if split=='cal':
    intercept,slope=platt(p[:,0],h,np.ones(N,bool),parameters=True)
    save('candidate_calibration',[[str(z['run']) if 'run' in z else 'PST2',intercept,slope]],
         ['Run','Intercept','Slope'])
cols=['Rule','Exact','Single','Multiple','Empty','Mean count','Precision','Recall','Micro F1']
save('rules',[[name,*stats(k)] for name,k in [('Default 0.50',base),('Tuned cutoff',oof[0]),('Always one',np.ones(N,int)),('At least one + tuned extras',oof[1]),('Known count (diagnostic)',n),('Decoder count + flat ranking',K)]],cols)
save('sweep',[[t,*stats(choose(t))] for t in grid],['Cutoff']+cols[1:])
bins=[]
reli=[]
for name,conf in [('Raw',p[:,0]),('Recalibrated',cal)]:
    ece=0
    for i in range(10):
        m=(conf>=i/10)&(conf<(i+1)/10 if i<9 else conf<=1)
        if m.any():
            diff=h[m].mean()-conf[m].mean()
            ece+=abs(diff)*m.mean()
            bins.append([name,i/10,(i+1)/10,m.sum(),conf[m].mean(),h[m].mean(),diff,seq[m].mean()])
    reli.append([name,conf.mean(),h.mean(),ece,((conf-h)**2).mean()])
save('reliability',reli,['Score','Mean confidence','Top1 hit','ECE','Brier'])
save('bins',bins,['Score','Lower','Upper','Rows','Mean confidence','Top1 hit','Gap','Decoder exact'])
def mean(x,m):
    return x[m].mean() if m.any() else np.nan
def by(name,values,order):
    rows=[]
    for v in [None]+list(order):
        m=(values==v) if v is not None else np.ones(N,bool)
        rows.append(['All' if v is None else v,m.sum(),mean(n>1,m),mean(seq,m),mean(seq,m&(n==1)),mean(seq,m&(n>1)),mean(K==n,m),
                     seq_hits[m].sum()/n[m].sum() if m.any() else np.nan,
                     mean(exact(base),m),mean(base==0,m),mean(h,m),mean(exact(oof[1]),m),mean(K>1,m&(n>1)),mean(K>1,m&(n==1))])
    save(name,rows,['Group','Rows','Multi share','Decoder exact','Single','Multiple','Count correct','Code recall','Flat exact','Empty','Top1 hit','Tuned + first','Multi detected','False split'])
by('language',lang,pd.Series(lang).value_counts().index)
by('occupation_count',n,range(1,6))
edges=[0,1,10,50,100,500,1000,np.inf]
bands=['Unseen','1–9','10–49','50–99','100–499','500–999','1,000+']
per=np.where(y>=0,freq[y],np.inf)
by('rarest_code',np.array(bands)[np.digitize(per.min(1),edges)-1],bands)
rows=[]
fmatch=(y[:,:,None]==rank[:,None,:5])&(y[:,:,None]>=0)
for label,l,r in zip(bands,edges,edges[1:]):
    m=(per>=l)&(per<r)
    if not m.any():continue
    counts=np.bincount(y[m],minlength=len(freq))
    correct=np.bincount(y[m],weights=seq_hits[m],minlength=len(freq))
    mask=counts>0
    rows.append([label,mask.sum(),m.sum(),seq_hits[m].mean(),(correct[mask]/counts[mask]).mean(),
                 (fmatch&(g<base[:,None])[:,None,:]).any(2)[m].mean(),fmatch.any(2)[m].mean(),
                 (fmatch&(g<oof[1,:,None])[:,None,:]).any(2)[m].mean()])
save('code_frequency',rows,['Training rows','Distinct codes','Gold labels','Decoder recall','Macro recall','Flat recall','Top5 recall','Tuned + first recall'])
save('count_confusion',[[i,*[int(((n==i)&(K==j)).sum()) for j in range(6)]] for i in range(1,6)],['True count']+['Pred '+str(i) for i in range(6)])
save('routing',[[t,m.sum(),m.mean(),mean(exact(base),m),mean(seq,m),np.where(m,exact(base),seq).mean()] for t in [.5,.6,.7,.8,.9,.95,.99] for m in [(p[:,0]>=t)&(p[:,1]<.05)]],['Min top','Rows','Coverage','Flat exact','Decoder exact','Hybrid exact'])
print('N, groups, seq, flat, multi, max sixth',N,len(np.unique(groups)),seq.mean(),exact(base).mean(),(n>1).sum(),p[:,5].max())
for name in ['rules','reliability','folds','code_frequency','count_confusion','routing']:
    print(tables[name].round(4).to_string(index=False))
seg=[]
for title,mask in [('All',n>0),('Singles',n==1),('Multiples',n>1)]+[(v,lang==v) for v in pd.Series(lang).value_counts().index]:
    def err(conf):
        return sum(abs((h[b]-conf[b]).sum()) for i in range(10)
                   for b in [mask&(np.minimum((conf*10).astype(int),9)==i)])/mask.sum()
    seg.append([title,mask.sum(),p[mask,0].mean(),cal[mask].mean(),h[mask].mean(),err(p[:,0]),err(cal),
                hits[mask,1].mean(),p[mask,1].mean(),mean(oof[1]>1,mask&(n>1)),mean(oof[1]>1,mask&(n==1))])
save('calibration_groups',seg,['Group','Rows','Raw top','Fitted top','Top1 hit','Raw ECE','Fitted ECE','Rank 2 hit','Rank 2 score','Tuned detects multi','Tuned false split'])
save('multiples',[[t,(k>1).mean(),mean(k>1,n>1),mean(k>1,n==1),mean(exact(k),n==1),mean(exact(k),n>1),exact(k).mean()] for t in [.01,.02,.03,.05,.075,.10,.15,.2,.25,.3,.4,.5] for k in [choose(t,1)]],['Extra cutoff','Predicted multi','Multi detected','False split','Single','Multiple','Exact'])
# Compare single occupations with English using the same codes and code weights on both sides.
matched=[]
for v in pd.Series(lang).value_counts().index:
    if v=='en':continue
    m=(n==1)&(lang==v)
    e=(n==1)&(lang=='en')
    def agg(mask):
        return np.bincount(y[mask,0],minlength=len(freq)),np.bincount(y[mask,0],weights=seq[mask],minlength=len(freq))
    a1,b1=agg(m)
    a2,b2=agg(e)
    keep=(a1>0)&(a2>0)
    if keep.any():
        w=np.minimum(a1,a2)[keep]
        rate1=np.average(b1[keep]/a1[keep],weights=w)
        rate2=np.average(b2[keep]/a2[keep],weights=w)
        matched.append([v,keep.sum(),a1[keep].sum(),a2[keep].sum(),rate1,rate2,rate1-rate2])
save('matched_singles',matched,['Language','Distinct codes','Rows','English rows','Language exact','English exact','Difference'])
print('Count errors, same-count errors, decoder errors, pairs exact',sum(n!=K),sum((n==K)&~seq),sum(~seq),sum((n==2)&seq))
from html import escape
doc=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PST2 • checkpoint validation</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#162f3d;background:#f8faf9;margin:0 auto;max-width:1240px;padding:4vw}
header{padding:24px 4%;background:#123447;color:white;border-radius:12px}header p{color:#b9e7df;letter-spacing:.08em;font-weight:650}
h1{font-size:clamp(26px,4vw,43px);line-height:1.15;margin:12px 0}
h2{margin:36px 0 6px;font-size:23px}p{max-width:90ch}nav{display:flex;flex-wrap:wrap;gap:18px;margin:20px 0}a{color:#07685c}
section{overflow:auto;background:white;border:1px solid #d9e5e3;border-radius:8px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px;border-bottom:1px solid #e5eced}th{color:white;background:#20465b;vertical-align:bottom}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;white-space:nowrap}td:first-child{background:#f2f6f6;font-weight:600}
tr:hover{background:#e5f3ee}small{color:#476371}strong{color:#106859}
@media print{body{padding:0}section{overflow:visible}td,th{font-size:10px;padding:4px}th{color:black}tr{break-inside:avoid}nav{display:none}}
</style><header><p>OCCPAST &nbsp; / &nbsp; PST2 &nbsp; / &nbsp; SEED 42</p><h1>Best checkpoint evaluation</h1>SPLIT_SUMMARY</header>
<nav><a href="#language">Language</a><a href="#occupation_count">Occupation count</a><a href="#code_frequency">Frequency</a><a href="#rules">Flat decoding</a><a href="#reliability">Calibration</a><a href="#routing">Routing</a></nav>''']
def section(key,title,description,cols=None,bar=None):
    t=tables[key]
    if cols:t=t[cols]
    doc.append(f'<h2 id="{key}">{title}</h2><p>{description}</p><section><table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in t.columns)+'</tr></thead><tbody>')
    for row in t.itertuples(index=False,name=None):
        s='<tr>'
        for c,v in zip(t.columns,row):
            style=''
            if pd.isna(v): val='—'
            elif isinstance(v,str):val=escape(v)
            elif c in ('Mean count','Brier'):val=f'{v:.4f}'
            elif c in ('Group','Rows','Gold labels','Distinct codes','True count','English rows','Fold','Held rows','Require first') or c.startswith('Pred '):val=f'{v:,}'
            else:
                val=f'{v:.2%}'
                if c==bar:style=f' style="background:linear-gradient(90deg,#bce6d9 {v:.1%}, transparent {v:.1%})"'
            s+=f'<td{style}>{val}</td>'
        doc.append(s+'</tr>')
    doc.append('</tbody></table></section>')
doc[0]=doc[0].replace("SPLIT_SUMMARY", f"{N:,} {split} strings · {n.sum():,} gold labels · {len(freq):,} output classes")
doc.append(f'<p><strong>{seq.mean():.2%} decoder exact match</strong> versus {exact(base).mean():.2%} with the standard flat classifier. Exact match requires the full set of distinct codes, in any order. All decoder results use free, constrained generation with no gold count. Dashes mean no observations.</p>')
section('language','Performance by language','Rows are ordered by validation support. Differences in the share of multi-occupation strings and in code frequency can affect language comparisons. Treat small samples cautiously. Flat exact uses the standard 50% cutoff. Tuned + first always includes the best-ranked code and uses a fitted threshold for others.', ['Group','Rows','Multi share','Decoder exact','Single','Multiple','Code recall','Flat exact','Tuned + first','Empty'],'Decoder exact')
section('matched_singles','Comparing the same single occupations with English','For each language, only single codes also found in English validation are included. Both sides weight each code by the smaller of its two row counts. The English reference therefore changes by language. This adjusts for occupational mix, not differences in source, wording, training coverage or translation quality.')
section('occupation_count','How many occupations were recorded?','Groups count distinct gold codes. Count correct only requires the right number of codes. Code recall credits individual correct codes even if others are missing.', ['Group','Rows','Decoder exact','Count correct','Code recall','Flat exact','Tuned + first','Empty'],'Decoder exact')
section('count_confusion','Number of codes returned by the decoder','Each row gives the actual count and each column gives the predicted count. Values are numbers of strings.')
section('code_frequency','Code retrieval by training frequency','Frequency counts training rows containing the code across all languages, before sampling or augmentation. Each gold label contributes once. Macro recall weights each distinct validation code equally. Top5 measures retrieval in the first five flat choices.',bar='Decoder recall')
section('rarest_code','Full strings grouped by their rarest code','Each string contributes once, based on its least frequent gold label. Single and Multiple separate rarity from the difficulty of returning several codes.', ['Group','Rows','Multi share','Decoder exact','Single','Multiple','Flat exact','Tuned + first'],'Decoder exact')
section('rules','Flat decoding alternatives','Exact match was optimised over 1% to 95% in one-point increments using five grouped folds. Each row is evaluated using a threshold fitted on the other folds. All rules cap output at five. Known count uses the true count only as a diagnostic. Decoder count requires running both heads. Precision, recall and F1 are micro-averages.',bar='Exact')
section('folds','Threshold selection','Require first = 1 always returns the top code. The fitted cutoff then governs ranks two through five. Each input token sequence belongs to just one fold.')
section('reliability','Does top confidence predict a correct first choice?','The event is that the first code belongs to the gold set. A logistic mapping of the top logit is fitted out of fold. This changes confidence, not rank. Expected calibration error (ECE) uses ten equal-width bins weighted by support. Smaller ECE and Brier score are better. These are not probabilities that the entire set is correct.')
section('bins','Reliability by confidence band','Gap is the observed hit rate minus the mean confidence. Positive gaps indicate underconfidence. Bands include their lower boundary. Empty bands are omitted.',bar='Top1 hit')
section('calibration_groups','Where the flat scores are reliable','Raw and fitted top scores estimate the chance the first code is present. Rank 2 hit tests membership of the second-ranked code. Tuning refers to the rule requiring the first code. ECE is noisy for small groups.')
section('multiples','Trade-off when adding further codes','With the top choice always included, lower cutoffs increase recovery of extra codes but also introduce false splits. The thresholds here are exploratory, not independent test estimates.',bar='Multiple')
section('routing','Exploratory shortcut for confident single predictions','Use the flat prediction if the best score reaches the indicated cutoff and the second is below 5%. Otherwise use the sequence decoder. Flat and decoder exact here refer to routed rows only. Hybrid exact covers all rows. Coverage is not a measured speedup.',bar='Coverage')
doc.append(f'<p><small>{escape(str(z["run"])) if "run" in z else "PST2"} · inference_weights.bin · {len(np.unique(groups)):,} distinct tokenised inputs. {"Validation informed checkpoint selection." if split=="val" else "The separate calibration split was used for fitting."} Calibration folds prevent direct threshold fitting on scored inputs but do not replace an independent test. Always returning a code is evaluated only on labelled rows and should not override abstention for unseen input types.</small></p></html>')
(out/'report.html').write_text(''.join(doc),encoding='utf8')
with zipfile.ZipFile(out/'evaluation.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for f in [out/'report.html',*[out/(k+'.csv') for k in tables],Path(__file__),Path(__file__).with_name('audit_pst2_checkpoint.py')]:
        archive.write(f,f.name)
