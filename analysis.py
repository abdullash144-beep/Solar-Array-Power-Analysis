"""May 2024 | Run from the project directory. All dates are UTC."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='1'
from pathlib import Path
import math,time,pickle
import numpy as np, pandas as pd
out=Path('results')
out.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(out/(name+'.csv'),float_format='%.10g')
def utc(day): return pd.Timestamp('2024-05-%02d'%day,tz='UTC')
d=pd.read_csv('data/RAW_Satellite_Power_Panel1_Panel2_May2024.csv')
d.index=pd.to_datetime(d.pop('timestamp'),utc=True)
w=pd.read_excel('data/All_spaceweather_5M.xlsx',sheet_name='goess_part_flux_P5M')
t=pd.to_datetime(w.pop(w.columns[0]),utc=True)
grid=pd.date_range(utc(1),periods=len(w),freq='5min')
missing=grid[grid<=t.max()].difference(t.dropna())
print('Missing GOES',missing,'Duplicates',t.dropna().duplicated().sum())
assert d.index.equals(pd.date_range(utc(1),periods=len(d),freq='min')) and d.notna().all().all()
assert (d>=0).all().all()
d.columns='v0 i0 v1 i1 V1 I1 P1 V2 I2 P2 W'.split()
errors=[(d.V1*d.I1-d.P1).abs().max(),(d.V2*d.I2-d.P2).abs().max(),(d.P1+d.P2-d.W).abs().max()]
for x,y in zip(['v0','i0','v1','i1'],['V1','I1','V2','I2']):assert (d[x]/1000-d[y]).abs().max()<1e-6
assert max(errors)<1e-6
print('Max absolute power discrepancies',errors)
save(d.describe().T,'telemetry')
bad=w.isin([-100000,-999.9,-1000])
save(pd.DataFrame({'type':w.dtypes.astype(str),'missing':w.isna().sum(),'sentinel':bad.sum(),'valid':w.mask(bad).count()}),'quality')
w=w.mask(bad)
w.columns='p1 p5 p10 p30 p50 p100 e8 e2 e4 density temp sw speed heat ae al au D H ad ah bx by bz'.split()
print('P10 printed/grid',t[w.p10.idxmax()],grid[w.p10.idxmax()],'H printed/grid',t[w.H.idxmin()],grid[w.H.idxmin()])
g=w.iloc[:,:6].set_axis(t).loc[t.notna().values].reindex(grid)
env=w[['H','bz','speed']].set_axis(grid).join(g)
save(env,'weather')
# Right edge labels. At issue t the last complete observation covers [t-5,t).
d['f']=(d.W>0.5).astype(float)
b=d.resample('5min',label='right').mean()
b=b[d.W.resample('5min',label='right').size()==5]
s=d.W.iloc[:7*1440]
ac=pd.Series({i:s.autocorr(i) for i in range(65,126)})
period=int(ac.idxmax())
freq=np.fft.rfftfreq(len(s)); spec=abs(np.fft.rfft(s-s.mean()))
print('ACF',period,ac.max(),'FFT',1/freq[spec.argmax()])
save(ac.to_frame('acf'),'acf')
assert period%5==0
m=period//5
issue=b.index[2:-3]
target=issue+pd.Timedelta('15min')
y=b.W.loc[target].to_numpy()
f=b.f.loc[target].to_numpy()
phase=np.arange(5,len(b))%m
a=b[['W','V1','V2','I1','I2']].copy()
a=a.join(a.diff().add_prefix('delta_')).join(b.W.rolling(3).mean().rename('mean15'))
orbit=pd.DataFrame(index=b.index)
for k in range(1,4):
    angle=2*np.pi*k*np.arange(len(b))/m
    orbit['sin'+str(k)]=np.sin(angle)
    orbit['cos'+str(k)]=np.cos(angle)
weather=env.copy()
weather.iloc[:,3:]=np.log1p(weather.iloc[:,3:])
weather=weather.join(weather[['H','bz']].diff().add_prefix('delta_'))
weather=weather.shift(2).reindex(b.index) # 5 extra minutes after window closes
X={k:pd.concat(v,axis=1).loc[issue] for k,v in zip('ABCD',[[a],[a,orbit],[a,weather],[a,orbit,weather]])}
save(X['D'].loc[issue<utc(8)].corr(),'correlation')
print('Raw, full blocks, usable',len(d),len(b),len(y))
# Small transparent NumPy implementations. Binned gradient boosting uses depth-one trees.
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-35,35)))
def fit(kind,x,z):
    if kind=='Elastic':
        beta=np.zeros(x.shape[1]); avg=z.mean();r=z-avg
        for _ in range(65):
            for j,v in enumerate(x.T):
                r+=v*beta[j]
                c=v@r/len(r)
                beta[j]=np.sign(c)*max(abs(c)-.0005,0)/(v@v/len(v)+.002)
                r-=v*beta[j]
        return (kind,avg,beta)
    if kind=='MLP':
        rng=np.random.default_rng(43)
        weights=[rng.normal(0,.24,(x.shape[1],24)),np.zeros(24),rng.normal(0,.15,24),np.array(0.)]
        first=[0]*4;second=[0]*4
        for epoch in range(36):
            for ids in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/128)):
                u=x[ids];A,B,C,D=weights
                h=np.tanh(u@A+B);e=(h@C+D-z[ids])/len(u)
                dh=np.outer(e,C)*(1-h*h)
                for j,grad in enumerate([u.T@dh,dh.sum(0),h.T@e,e.sum()]):
                    first[j]=.9*first[j]+.1*grad
                    second[j]=.999*second[j]+.001*grad**2
                    weights[j]-=.002*first[j]/(np.sqrt(second[j])+1e-8)
        return (kind,*weights)
    logistic=kind=='gate'
    edges=np.quantile(x,np.arange(1,32)/32,axis=0).T
    bins=np.array([np.searchsorted(q,v) for q,v in zip(edges,x.T)])
    base=0. if logistic else z.mean()
    pred=np.full(len(x),base)
    rules=[]
    for _ in range(90):
        p=sigmoid(pred) if logistic else pred
        grad=z-p; h=p*(1-p) if logistic else np.ones(len(p))
        G,H=grad.sum(),h.sum();best=-np.inf
        for j,v in enumerate(bins):
            l=np.bincount(v,grad,minlength=32).cumsum()[:-1]
            n=np.bincount(v,h,minlength=32).cumsum()[:-1]
            gain=l*l/(n+1)+(G-l)**2/(H-n+1)
            k=gain.argmax()
            if gain[k]>best:
                best=gain[k];rule=(j,edges[j,k],.15*l[k]/(n[k]+1),.15*(G-l[k])/(H-n[k]+1))
        j,q,left,right=rule
        pred+=np.where(x[:,j]<=q,left,right);rules.append(rule)
    return kind,base,rules
def predict(model,x):
    k,*p=model
    if k=='Elastic':return p[0]+x@p[1]
    if k=='MLP':return np.tanh(x@p[0]+p[1])@p[2]+p[3]
    v=np.full(len(x),p[0])
    for j,q,l,r in p[1]:v+=np.where(x[:,j]<=q,l,r)
    return sigmoid(v) if k=='gate' else v
def run(group,start,stop):
    tr=target<utc(start)-pd.Timedelta('90min')
    te=(issue>=utc(start))&(target<utc(stop))
    assert target[tr].max()+pd.Timedelta('90min')<issue[te].min()
    raw=X[group].to_numpy(); q1,med,q3=np.nanquantile(raw[tr],[.25,.5,.75],axis=0)
    x=np.clip((np.where(np.isnan(raw),med,raw)-med)/np.where(q3-q1<1e-7,1,q3-q1),-6,6)
    assert np.isfinite(x).all()
    u,v=x[tr],x[te];z=y[tr];lit=f[tr]
    records=[];preds={}
    def model(name,train,forecast):
        t0=time.perf_counter();obj=train();t1=time.perf_counter()
        pred=np.maximum(0,forecast(obj));t2=time.perf_counter()
        preds[name]=pred
        err=pred-y[te]
        records.append([start,group,name,len(z),len(err),abs(err).mean(),np.mean(err**2)**.5,t1-t0,t2-t1,len(pickle.dumps(obj))])
    model('Phase',lambda:np.array([z[phase[tr]==i].mean() for i in range(m)]),lambda obj:obj[phase[te]])
    for kind in ['Elastic','MLP','Direct']:
        model(kind,lambda:fit(kind,u,z),lambda obj:predict(obj,v))
    for name,gate,sel in [('Binary',(lit>0)*1.,lit>0),('Fraction',lit,lit==1)]:
        model(name,lambda:(fit('gate',u,gate),fit('level',u[sel],z[sel])),lambda obj:predict(obj[0],v)*predict(obj[1],v))
    return pd.DataFrame(records,columns='day group model train n MAE RMSE fit_s predict_s bytes'.split()),pd.DataFrame(preds,index=target[te])
cv=[];forecasts={}
for start,stop in [(8,12),(12,16),(16,20)]:
    for group in X:
        scores,pr=run(group,start,stop)
        cv.append(scores);forecasts[group,start]=pr
cv=pd.concat(cv);save(cv,'folds')
rank=cv.groupby(['group','model']).MAE.mean().sort_values()
print(rank);save(rank.to_frame(),'ranking')
group=next(g for g,k in rank.index if k!='Phase')
winner=rank.index[0][1]
oof=pd.concat([forecasts[group,i] for i in (8,12,16)])
# Fixed training end for both calibration and test. Split by target and issue.
cost,pr=run(group,20,28)
save(cost.drop(columns=['MAE','RMSE']),'cost')
cal=pr.loc[pr.index<utc(23)]
test=pr.loc[pr.index>=utc(23)+pd.Timedelta('15min')].copy()
res=abs(cal[winner]-b.W.loc[cal.index])
radius=np.sort(res)[math.ceil(.9*(len(res)+1))-1]
names=list(test)
test['actual']=b.W.loc[test.index];test['fraction']=b.f.loc[test.index]
test['lower']=(test[winner]-radius).clip(lower=0);test['upper']=test[winner]+radius
test['covered']=test.actual.between(test.lower,test.upper)
save(test,'test')
print('Winner',group,winner,'radius coverage width',radius,test.covered.mean(),(test.upper-test.lower).mean())
def holm(p):
    order=np.argsort(p); adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return adj
def dm(x,lag):
    z=x-x.mean();n=len(z)
    variance=z@z+2*sum((1-j/(lag+1))*(z[j:]@z[:-j]) for j in range(1,lag+1))
    se=math.sqrt(max(variance,0))/n
    return [x.mean(),se,x.mean()-1.96*se,x.mean()+1.96*se,math.erfc(abs(x.mean())/(se*math.sqrt(2))) if se else 1]
truth=test.actual
loss=test[names].sub(truth,axis=0).abs()
save(loss.groupby(loss.index.day).mean(),'daily')
rows=[];stats=[]
for name in names:
    diff=test[name]-truth
    on=test.fraction>0;decision=test[name]>.5
    energy=diff.groupby(np.arange(len(diff))//m).sum().iloc[:len(diff)//m]/12
    rows.append([name,abs(diff).mean(),np.sqrt((diff**2).mean()),1-(diff**2).sum()/((truth-truth.mean())**2).sum(),abs(diff[test.fraction==1]).mean(),2*(on&decision).sum()/(on.sum()+decision.sum()),(decision==on).mean(),abs(energy).mean(),diff.mean()])
    if name!='Phase':
        for L in (m,2*m,4*m):stats.append([name,L,*dm((loss[name]-loss.Phase).to_numpy(),L)])
metrics=pd.DataFrame(rows,columns='model MAE RMSE R2 litMAE F1 accuracy Wh bias'.split()).set_index('model')
save(metrics,'metrics');print(metrics.to_string())
stat=pd.DataFrame(stats,columns='model lag delta SE low high p'.split())
stat['holm']=stat.groupby('lag').p.transform(lambda x:holm(x.values))
save(stat,'dm');print(stat[stat.lag==m].to_string())
conditions=[]
for subset,pr0 in [('test',test),('development',oof)]:
    ff=b.f.loc[pr0.index];hh=env.H.reindex(pr0.index-pd.Timedelta('5min')).values
    for label,mask in [('off',ff==0),('full',ff==1),('partial',ff.between(.001,.999)),('quiet',abs(hh)<=30),('disturbed',hh<=-100)]:
        tmp=pr0.loc[mask,names]
        conditions.append([subset,label,len(tmp),*(tmp.sub(b.W.loc[tmp.index],axis=0).abs().mean())])
cond=pd.DataFrame(conditions,columns=['split','regime','n']+names)
save(cond,'conditions');print(cond.to_string())
save(test.loc[loss[winner].nlargest(15).index],'worst')
# Bonus: minute-level contiguous generating passes, exclude truncated edge runs.
runs=d.f.ne(d.f.shift()).cumsum()
lit=d[d.f==1]
passes=lit.groupby(runs).agg({k:'mean' for k in ['P1','P2','V1','I1','V2','I2','W']})
passes['minutes']=lit.groupby(runs).size()
passes.index=pd.DatetimeIndex(lit.index.to_series().groupby(runs).min())
passes=passes[(passes.index>d.index.min())&(passes.index+pd.to_timedelta(passes.minutes,unit='min')<=d.index.max())]
passes['ratio']=passes.P1/passes.P2
cols='W P1 P2 ratio V1 I1 V2 I2'.split()
passes['H']=env.H.reindex(passes.index.floor('5min')).values
passes['P10']=env.p10.reindex(passes.index.floor('5min')).values
passes['state']=np.select([passes.H<=-100,abs(passes.H)<=30],['disturbed','quiet'],'intermediate')
save(passes,'passes');summary=passes.groupby('state')[cols+['minutes']].mean()
save(summary,'pass_summary');print(passes.state.value_counts(),summary.to_string())
# Shuffle whole 4-pass blocks of outcomes relative to fixed weather labels.
# Bootstrap consecutive blocks of paired records to retain short serial dependence.
rng=np.random.default_rng(202405)
def compare(size):
    n=len(passes)//size*size
    ids=np.arange(n).reshape(-1,size)
    values=passes[cols].values[:n]
    high=passes.state.values[:n]=='disturbed';low=passes.state.values[:n]=='quiet'
    def delta(v,h,l):return v[h].mean(0)-v[l].mean(0)
    observed=delta(values,high,low)
    boot=[];hits=np.zeros(len(cols))
    for _ in range(5000):
        shuffled=values[rng.permutation(ids).ravel()]
        hits+=abs(delta(shuffled,high,low))>=abs(observed)
        i=ids[rng.integers(len(ids),size=len(ids))].ravel()
        if high[i].any() and low[i].any():boot.append(delta(values[i],high[i],low[i]))
    p=(1+hits)/5001
    return pd.DataFrame(dict(block=size,n=n,storm=high.sum(),quiet=low.sum(),delta=observed,low=np.quantile(boot,.025,axis=0),high=np.quantile(boot,.975,axis=0),p=p,holm=holm(p),replicates=len(boot)),index=cols)
bonus=pd.concat([compare(k) for k in (4,8)])
save(bonus,'bonus');print(bonus.head(8).to_string())
# Continuous exposure sensitivity. Common support across all delays.
lag=[]
for key in ['H','p10']:
    for h in range(25):
        t0=passes.index.floor('5min')-pd.Timedelta(hours=h,minutes=5)
        v=env[key].reindex(t0).to_numpy()
        mask=(passes.index>=utc(2)+pd.Timedelta('5min'))&np.isfinite(v)
        r=passes.loc[mask,cols].rank().corrwith(pd.Series(v[mask],index=passes.index[mask]).rank())
        lag.append([key,h,mask.sum(),*r])
lags=pd.DataFrame(lag,columns=['indicator','hours','n']+cols)
save(lags,'lags');print(lags.groupby('indicator')[['P1','P2','W']].agg(['min','max']))
# Exposure sensitivity to retaining the printed clock for SYM-H.
for offset in (0,15):
    v=env.H.reindex(passes.index.floor('5min')-pd.Timedelta(minutes=offset)).values
    print('Minutes shifted',offset,'W contrast',passes.W[v<=-100].mean()-passes.W[abs(v)<=30].mean())
assert len(test)==1437 and np.isfinite(test[names]).all().all() and (test.lower<=test.upper).all()
assert cal.index.max()<test.index.min() and (test[names]>=0).all().all()
print('Checks passed')
# Charts use only Pillow and the computed tables. No network calls.
from PIL import Image,ImageDraw,ImageFont
def font(n):
    for path in ['C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','DejaVuSans.ttf']:
        try:return ImageFont.truetype(path,n)
        except OSError:pass
    return ImageFont.load_default(size=n)
def plot(file,title,labels,series,unit):
    im=Image.new('RGB',(1200,490),'white');pen=ImageDraw.Draw(im)
    navy='#102F4B';pen.text((32,15),title,font=font(32),fill=navy)
    vals=np.array(list(series.values()),float)
    lo,hi=vals.min(),vals.max()
    def xx(j):return 115+1030*j/(len(labels)-1)
    def yy(v):return 394-275*(v-lo)/max(hi-lo,1e-12)
    for v in np.linspace(lo,hi,5):
        pen.line((114,yy(v),1150,yy(v)),fill='#D9E3E9',width=2)
        pen.text((104,yy(v)),f'{v:.3f}',anchor='rm',font=font(18),fill=navy)
    for j in np.linspace(0,len(labels)-1,7).astype(int):
        pen.text((xx(j),410),str(labels[j]),font=font(18),anchor='mt',fill=navy)
    for j,(key,v) in enumerate(series.items()):
        c=['#087D83','#C55427','#554AA6'][j]
        pen.text((114+j*310,67),key,font=font(23),fill=c)
        pen.line([(xx(i),yy(z)) for i,z in enumerate(v)],fill=c,width=4)
    pen.text((600,465),unit,anchor='mm',font=font(18),fill=navy)
    im.save(out/(file+'.png'))
    if 'get_ipython' in globals():
        from IPython.display import display
        display(im)
plot('period','Training autocorrelation peaks at 90 minutes',ac.index,{'Correlation':ac.values},'Lag in minutes')
sample=test.iloc[:72]
plot('track','23 May | Forecast and observed generation',sample.index.strftime('%H:%M'),{'Measured W':sample.actual,'Phase W':sample.Phase,'Fraction W':sample.Fraction},'Target block end in UTC')
profile=(test.Phase-truth).groupby(np.arange(len(test))%m).agg(['mean','std'])
plot('errors','Errors concentrate near switching phases',profile.index,{'Bias W':profile['mean'],'Standard deviation W':profile['std']},'Five-minute position from first test block')
for key in ['H','p10']:
    tmp=lags[lags.indicator==key]
    plot('lag_'+key,'Pass power and prior '+key+' | Exploratory rank correlations',tmp.hours.values,{c:tmp[c].values for c in ['P1','P2','W']},'Additional delay in hours after a five-minute offset')
offset=(t.dropna()-grid[:t.count()]).dt.total_seconds().values[:145]/60
plot('clock','1 May | Clock offset after missing particle observations',list(range(len(offset))),{'Printed minus grid (min)':offset,'Reindexed grid (min)':np.zeros(len(offset))},'Row position, starting at midnight UTC')
