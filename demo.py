import numpy as np
from scipy.stats import t
from files import read_csv, write_csv

NAMES = ['intercept','tenure','education_after_12','sales','technical']


def design(rows):
    if any(r['role'] not in ('operations','sales','technical') for r in rows):
        raise ValueError('Unknown role')
    return np.array([[1,float(r['tenure']),float(r['education_years'])-12,
                      r['role']=='sales', r['role']=='technical'] for r in rows],dtype=float)


def fit(x,y):
    n,p = x.shape
    coef,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
    if rank < p or n <= p:
        raise ValueError('Insufficient independent observations')
    inverse = np.linalg.inv(x.T@x)
    leverage = ((x@inverse)*x).sum(axis=1)
    if np.any(leverage >= 1-1e-10):
        raise ValueError('HC3 undefined for unit leverage')
    scaled = (y-x@coef)/(1-leverage)
    weighted = x*scaled[:,None]
    covariance = inverse@weighted.T@weighted@inverse
    standard_error = np.sqrt(np.diag(covariance))
    return coef,standard_error


def vif(x,j):
    predictors = np.delete(x,j,axis=1)
    target = x[:,j]
    residual = target-predictors@np.linalg.lstsq(predictors,target,rcond=None)[0]
    return np.sum((target-target.mean())**2)/np.sum(residual**2)


def main():
    rows = read_csv('pay.csv')
    x = design(rows)
    y = np.array([float(r['annual_pay']) for r in rows])
    split = np.random.default_rng(19).permutation(len(y))
    train, test = split[:800],split[800:]
    coef,se = fit(x[train],y[train])
    margin = t.ppf(.975,len(train)-len(coef))*se
    estimates = []
    for j,name in enumerate(NAMES):
        values = [coef[j],se[j],coef[j]-margin[j],coef[j]+margin[j]]
        estimates.append([name,*np.round(values,3),round(vif(x[train],j),3) if j else None])
    write_csv('coefficients.csv',['term','estimate','hc3_se','lower_95','upper_95','vif'],estimates)
    summary = []
    for model, pred in [('train_mean',y[train].mean()),('ols',x[test]@coef)]:
        diff = y[test]-pred
        summary.append([model,len(test),round(np.mean(abs(diff)),2),round(np.sqrt(np.mean(diff**2)),2)])
    write_csv('holdout.csv',['model','n','mae','rmse'],summary)
    print(summary,estimates[1])


if __name__ == '__main__':
    main()
