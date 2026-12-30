from MLs import *
from tuner import *
import MLs, tuner
from gen_data import *

# Simulator for Checking the External Validity
def run_simul(
    *,
    reps: int,
    lambda_: float,
    nu: Optional[float] = None,
    beta0: Optional[float] = 0.1,
    beta1: Optional[float] = None,
    beta2: Optional[float] = None,
    beta3: Optional[float] = None,
    beta4: Optional[float] = None,
    crate: float,
    dist: str = "weibull",
    ratio: float = 0.8,
    kk: int = 5,
    val_type: str = "holdout",
    nobs: int = 1000,
    seed: int = 1,
    mtype: str,
    measure: str,
    tune_type: str = "RS"
) -> List[Dict[str, Any]]:


    rng = np.random.default_rng(seed+70000) #seed for train test split
    rng_int = np.random.default_rng(seed) #internal seed
    rng_ext = np.random.default_rng(seed+50000) #external seed
    base_seed = 42 # seed for ML models and HPO algorithms
    results_val: List[Dict[str, Any]] = []
    results_int: List[Dict[str, Any]] = []
    results_ext: List[Dict[str, Any]] = []
    results_vec: List[Dict[str, Any]] = [] # Vector of Chosen Hyperparams
    results_raw: List[Dict[str, Any]] = [] # raw HPO results
    
    for rr in tqdm.tqdm(range(reps)):
        MLs.MODEL_SEED = base_seed + rr
        tuner.TUNER_SEED = base_seed + rr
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

        nrows = len(dd_int)
        train_idx = rng.choice(nrows, size=int(0.80 * nrows), replace=False)
        mask = np.zeros(nrows, dtype=bool)
        mask[train_idx] = True
        Train_dat = dd_int.loc[mask].reset_index(drop=True)
        Test_dat = dd_int.loc[~mask].reset_index(drop=True)

        # Tuning Started
        tun_output = tune_int(dat=Train_dat, mtype=mtype, tune_type=tune_type,
                                       measure=measure, val_type=val_type, kk=kk, ratio=ratio)

        # Extract the parameters from the tuner result
        time_tun = tun_output["time_diff"]
        best_params_and_perf = tun_output["result"]          # final chosen HPO
        raw_hpo_result = tun_output["raw_result"]        # what HPO actually chose
        val_score = tun_output["result"]["perf"]
        tun_params = {k: v for k, v in tun_output["result"].items() if k != "perf"}

        # Internal, External Validation
        model_int = fit(dat=Train_dat,mtype=mtype, **tun_params)["model"]
        model_ext = fit(dat=dd_int,mtype=mtype, **tun_params)["model"]

        #[test perf, time taken]
        results_val.append({"Validation": val_score})
        results_int.append(
            {"Internal": evall(model=model_int,train_dat=Train_dat,test_dat=Test_dat, measure=measure, mtype=mtype),
             "Time": time_tun})
        results_ext.append(
            {"External": evall(model=model_ext,train_dat=dd_int,test_dat=dd_ext, measure=measure, mtype=mtype)})
        results_vec.append(tun_params)
        results_raw.append({**raw_hpo_result, "default_selected": tun_output["default_selected"]})

    return dict(validation_score=results_val,internal=results_int,external=results_ext,hyperparams=results_vec,raw=results_raw)
