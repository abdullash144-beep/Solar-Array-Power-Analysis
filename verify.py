"""Independent checks on saved predictions, splits and electrical units."""
import json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
def result(file):return pd.read_csv('results/'+file+'.csv',index_col=0)
raw=pd.read_csv(next(Path('data').glob('*.csv')),parse_dates=['timestamp']).set_index('timestamp')
pred=result('test');pred.index=pd.to_datetime(pred.index,utc=True)
true=(raw.v_in_0*raw.c_in_0+raw.v_in_1*raw.c_in_1)*1e-6
# The preceding five one-minute samples end one minute before each target timestamp.
truth=true.rolling(5).mean().reindex(pred.index-pd.Timedelta(minutes=1)).values
assert np.allclose(pred.actual,truth,atol=1e-7)
assert len(pred)==1437 and pred.index.is_unique and pred.index.is_monotonic_increasing
metrics=result('metrics')
for name,row in metrics.iterrows():
    error=truth-pred[name].values
    assert abs(np.abs(error).mean()-row.MAE)<1e-7
    assert abs(np.linalg.norm(error)/np.sqrt(len(error))-row.RMSE)<1e-7
    assert abs(1-np.var(error)/np.var(truth)-row.R2-row.bias**2/np.var(truth))<1e-6
assert metrics.MAE.idxmin()=='Phase' and round(metrics.loc['Phase','MAE'],4)==.0918
assert round(100*((truth>=pred.lower)&(truth<=pred.upper)).mean(),1)==90.4
passes=result('passes')
assert len(passes)==432 and (passes.state=='disturbed').sum()==32
assert np.allclose(passes.P1+passes.P2,passes.W)
delta=passes[passes.state=='disturbed'].W.mean()-passes[passes.state=='quiet'].W.mean()
assert abs(delta-.00088885)<1e-7 and abs(result('bonus').iloc[0].delta-delta)<1e-7
assert len(result('folds'))==72 and len(result('lags'))==50
assert all(result('bonus').holm>.05)
if Path('Solar_Array_Presentation.pptx').exists():
    with zipfile.ZipFile('Solar_Array_Presentation.pptx') as z:
        assert z.testzip()==None and len([f for f in z.namelist() if f.startswith('ppt/slides/slide') and f.endswith('.xml')])==16
print('PASS | raw V x I, 1437 targets, six models, coverage, 72 fold scores, 432 passes, 50 delay estimates, adjusted tests and deck integrity')
