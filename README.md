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

The `run_simul_ext` function in `simulation.py` runs a simulation experiment under a user-specified survival distribution, censoring rate, signal strength, and number of replications. Note that each function call produces results for one machine learning algorithm and one hyperparameter optimization algorithm under a given survival distribution.

The following example runs DeepSurv tuned by Bayesian Optimization (BO) using the IPA metric (see the paper) under a Weibull survival distribution with strong nonlinear signals. The experiment consists of 5 replications, meaning that the hyperparameter optimization procedure is performed 5 times.

```python
from simulation import *
import pandas as pd

signals = [3, 3, 4, 3, 3]  # Strong signal; see the paper

bo_Deep_IPA = run_simul_ext(
    seed=1,
    reps=5,
    lambda_=1,
    nu=1.5,
    beta0=signals[0],
    beta1=signals[1],
    beta2=signals[2],
    beta3=signals[3],
    beta4=signals[4],
    crate=0.2,
    dist="weibull",
    ratio=0.8,
    val_type="holdout",
    mtype="DeepSurv",
    measure="IPA",
    tune_type="BO"
)

hps = pd.DataFrame(bo_Deep_IPA['hyperparams'])  # Selected hyperparameters
ins = pd.DataFrame(bo_Deep_IPA['internal'])     # Internal test score
exs = pd.DataFrame(bo_Deep_IPA['external'])     # External test score
vals = pd.DataFrame(bo_Deep_IPA['validation_score'])  # Validation score
```
The run_simul_ext function returns a dictionary containing the following results:

- hyperparams: selected hyperparameters
- internal: performance on the internal test set
- validation_score: performance on the validation set used for hyperparameter optimization
- external: performance on an independently generated external dataset
