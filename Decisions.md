## 8. Technical decision log

|Choice|Alternative considered|Evidence, trade-off and limit|
|---|---|---|
|Predict a five-minute average 15 minutes ahead|Instantaneous output|Gives a short scheduling horizon and smooths minute noise. It obscures within-window peaks.|
|Keep two clocks|Apply one printed timestamp to all channels|Two independent event markers agree better. The exact averaging convention is uncertain.|
|Preserve valid extremes|Winsorize raw measurements|Storm peaks carry information. Mask documented numerical patterns only and audit counts.|
|Use phase means|Carry forward current power|A 15-minute shift can cross a switch. The 90-minute cycle repeats strongly. Phase drift is a risk.|
|Compare four feature groups|Screen on marginal correlation|Interactions can survive weak linear correlation. Removing phase increased MLP validation MAE from 0.117 to 1.631 W. Weather raised it to 0.206 W with phase.|
|Elastic net|Unpenalized linear fit|Regularization controls redundant channels. Additivity struggles with transitions.|
|Histogram boosting with two gates|Direct regression alone|The fractional gate improves test MAE over direct boosting by 0.027 W. Stumps miss interactions and the light proxy can misclassify faults.|
|Small neural network|Recurrent network|Explicit temporal features reduce the need for sequence memory. More parameters could overfit one month. Training depends on seed and scaling.|
|Frozen calibration split|Gaussian residual interval|Switching breaks constant-error assumptions. A pooled interval can still undercover transitions.|
|Paired HAC and pass blocks|Independent t tests|Repeated observations violate independence. Long dependence and a single event limit inference.|

### Complexity and operational costs

Let N denote blocks, d features, h hidden units, T boosting rounds, B bins, E epochs, K coordinate passes, F folds and G feature groups.

|Operation|Time|Working memory|
|---|---|---|
|Fixed lags, rolling mean, six harmonics and aligned feature matrix|O(Nd)|O(Nd)|
|61 fixed ACF lags and FFT|O(N log N)|O(N)|
|Correlation audit|O(Nd²)|O(Nd + d²)|
|Median and quantile preprocessing with sorting upper bound|O(dN log N)|O(Nd)|
|Phase reference as implemented, m positions|O(mN) fit and O(1) per prediction|O(N + m) temporary, O(m) stored|
|Elastic net|O(KNd)|O(Nd + N)|
|Histogram stumps after binning|O(Td(N+B))|O(Nd + Bd + T)|
|MLP, batch size b|O(ENdh)|O(Nd + dh + bh)|
|Group ablation|Sum of fit and validation costs across F × G runs|One active fit plus O(GN) cached predictions for a fixed model count|
|Permutation and bootstrap, R draws and P passes, q endpoints|O(RPq)|O(Pq + Rq)|

The gated model fits two ensembles. Prediction takes O(T) per ensemble, O(dh) for the network and O(d) for elastic net. Training times in results/cost.csv exclude shared preprocessing. Serialized bytes cover learned objects only. The phase table needs 18 stored means. The MLP is an alternative for transition-heavy operation. Monitor period and residual drift before extending beyond May.
