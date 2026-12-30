from simulation import *
import numpy as np
def simulation_wrapper(seed, reps, nobs, dist, signal, c=[1,8,16], basis=None, crate=0.3, ratio=0.8, kk=5, val_type='cv', mtype='RF', measure='C', tune_type='Default'):
    lambda_ = 1
    if dist == 'weibull':
        nu = 1.5
    elif dist == 'gompertz':
        nu = 2
    elif dist == 'loglogis':  # log logistic
        nu = 4
    else:
        raise ValueError("Invalid distribution type. Must be 'weibull', 'gompertz', or 'loglogis'.")
    c = sorted(c) # signal multiplier
    if signal == 'weak':
        ss = c[0]
    elif signal == 'med':
        ss = c[1]
    elif signal == 'strong':  # strong
        ss = c[2]
    else:
        raise ValueError("Invalid signal type. Must be 'weak', 'med', or 'strong'.")

    if basis is None:
        basis = [0.1, 0.2, 0.1, 0.3]

    bvec = ss * np.array(basis)

    results = run_simul(
        seed=seed,
        reps=reps,  # replications
        nobs=nobs,
        lambda_=lambda_,
        nu=nu,
        beta0=0.1,
        beta1=bvec[0],
        beta2=bvec[1],
        beta3=bvec[2],
        beta4=bvec[3],
        crate=crate,
        dist=dist,
        kk=kk,
        ratio=ratio,
        val_type=val_type,
        mtype=mtype,
        measure=measure,
        tune_type=tune_type
    )

    return {
        'hyperparams': pd.DataFrame(results['hyperparams']),
        'internal': pd.DataFrame(results['internal']),
        'external': pd.DataFrame(results['external']),
        'validation_score': pd.DataFrame(results['validation_score']),
        'raw': pd.DataFrame(results['raw'])
    }
