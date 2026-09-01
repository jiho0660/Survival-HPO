from tuner import *
from gen_data import *

# Simulator for Checking the External Validity
def run_simul_ext(
    *,
    reps: int,
    lambda_: float,
    nu: Optional[float] = None,
    beta0: Optional[float] = None,
    beta1: Optional[float] = None,
    beta2: Optional[float] = None,
    beta3: Optional[float] = None,
    beta4: Optional[float] = None,
    crate: float,
    dist: str = "Weibull",
    ratio: float = 0.8,
    kk: int = 5,
    val_type: str = "holdout",
    nobs: int = 1000,
    seed: int = 1,
    mtype: str,
    measure: str,
    tune_type: str = "RS"
) -> List[Dict[str, Any]]:


    rng = np.random.default_rng(seed+3) #seed for train test split
    rng_int = np.random.default_rng(seed) #internal seed
    rng_ext = np.random.default_rng(seed+10000) #external seed = internal seed + 10000
    results_val: List[Dict[str, Any]] = []
    results_int: List[Dict[str, Any]] = []
    results_ext: List[Dict[str, Any]] = []
    results_vec: List[Dict[str, Any]] = [] # Vector of Chosen Hyperparams
    for rr in tqdm.tqdm(range(reps)):
        # --- Data generation of Internal Set
        dist = dist.lower()
        dd_int = sur_gen(
            nobs=nobs,
            lambda_=lambda_,
            nu=nu,
            beta0=beta0,
            beta1=beta1,
            beta2=beta2,
            beta3=beta3,
            beta4=beta4,
            crate=crate,
            dist=dist,
            rng=rng_int,
        )
        dd_ext = sur_gen(
            nobs=nobs,
            lambda_=lambda_,
            nu=nu,
            beta0=beta0,
            beta1=beta1,
            beta2=beta2,
            beta3=beta3,
            beta4=beta4,
            crate=crate,
            dist=dist,
            rng=rng_ext,
        )
        else:
            raise ValueError("dist must be 'loglogis'")

        nrows = len(dd_int)
        train_idx = rng.choice(nrows, size=int(0.80 * nrows), replace=False)
        mask = np.zeros(nrows, dtype=bool)
        mask[train_idx] = True
        Train_dat = dd_int.loc[mask].reset_index(drop=True)
        Test_dat = dd_int.loc[~mask].reset_index(drop=True)


        # --- HPO (timing measured in seconds)
        def _timeit(fn):
            t0 = time.perf_counter()
            out = fn()
            t1 = time.perf_counter()
            return out, (t1 - t0)

        # Tuning Started
        tun, time_tun = _timeit(
            lambda: tune_int(dat=Train_dat, mtype=mtype, tune_type=tune_type, measure=measure, val_type=val_type, kk=kk, ratio=ratio)
        )

        # Extract the parameters from the tuner result
        tun_params = tun["result"].copy()
        val_score = tun["result"]["perf"]
        if "perf" in tun_params:
            del tun_params["perf"]

        # Check Internal Validation
        model_int = fit(dat=Train_dat,mtype=mtype, **tun_params)["model"]
        # Check External Validation
        model_ext = fit(dat=dd_int,mtype=mtype, **tun_params)["model"]

        #[test perf, time taken]
        results_val.append(
            {"Validation": val_score}
            )
        results_int.append(
            {"Internal": evall(model=model_int,train_dat=Train_dat,test_dat=Test_dat, measure=measure, mtype=mtype), "Time": time_tun}
            )
        results_ext.append(
            {"External": evall(model=model_ext,train_dat=dd_int,test_dat=dd_ext, measure=measure, mtype=mtype)}
            )
        results_vec.append(
            tun_params
        )

    return dict(validation_score=results_val,internal=results_int,external=results_ext,hyperparams=results_vec)
