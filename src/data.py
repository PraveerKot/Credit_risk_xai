
import numpy as np
import pandas as pd

def make_dataset(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    income = rng.normal(80_000, 25_000, n).clip(15_000, 300_000)
    dti = rng.beta(2,5, n) * 0.8
    fico = rng.normal(700, 60, n).clip(500, 850)
    late = rng.poisson(0.3, n)
    util = rng.beta(2.5, 3.5, n)
    age = rng.integers(18, 75, n)
    term = rng.choice([36, 60], n)
    # logit for PD
    z = -7.5 + 0.00003*(850-fico)**2 + 3*dti + 1.5*util + 0.4*(late>0) + 0.00001*(100_000-income) + 0.15*(term==60)
    p = 1/(1+np.exp(-z))
    y = rng.binomial(1, p)
    X = pd.DataFrame({
        'income': income, 'dti': dti, 'fico': fico, 'late': late, 'util': util, 'age': age, 'term': term
    })
    return X, pd.Series(y, name='default')
