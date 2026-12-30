# Survival-HPO

This GitHub repository provides the code used to reproduce the results reported in the paper. Most of the analyses were conducted in a Google Colab environment using Python.

To run the simulations, the following Python packages are required:

- sympy
- numpy
- torch
- torchtuples
- scikit-survival
- geneticalgorithm
- bayesian-optimization
- lifelines
- xgboost
- tqdm

## Simple Tutorial to Run a Single Experiment

First, download all Python files in this repository.

The following example runs DeepSurv tuned by Bayesian Optimization (BO) using the IPA metric (see the paper) under a Weibull survival distribution with strong nonlinear signals.

```python
from simulation import *
from Wrapper import *
import pandas as pd
import numpy as np

basis = [0.15, 0.2, 0.15, 0.15]
c_val = [1, 5, 20]

results = simulation_wrapper(
                seed=1,
                reps=10,
                nobs=1000,
                dist="weibull",
                signal="strong",
                c=c_val,
                basis=basis,
                crate=0.3,
                ratio=0.8,
                kk=5,
                val_type='holdout',
                mtype="DeepSurv",
                measure="IPA",
                tune_type="BO"
            )
```
lidation set used for hyperparameter optimization
- external: performance on an independently generated external dataset
