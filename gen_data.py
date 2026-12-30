from libs import * 

# ---- Simulators ----
def sur_gen(
    nobs: int,
    lambda_: float,
    nu: float,
    *,
    beta0: Optional[float] = None,
    beta1: Optional[float] = None,
    beta2: Optional[float] = None,
    beta3: Optional[float] = None,
    beta4: Optional[float] = None,
    crate: float,
    dist: str = "weibull",
    rng: np.random.Generator,
) -> pd.DataFrame:
    u = rng.random(nobs)
    # uniform covariates
    x1 = rng.random(nobs)
    x2 = rng.random(nobs)
    # normal covariates with random correlation
    rho = rng.uniform(0.3, 0.5)
    meanvec = np.zeros(3)
    covm = np.full((3, 3), rho)
    np.fill_diagonal(covm, 1.0)
    x3,x4,z5 = rng.multivariate_normal(meanvec, covm, nobs).T
    # one binary covariate
    x5 = (z5 > 0).astype(int)

    betas = [beta0, beta1, beta2, beta3, beta4]
    # highly non-linear predictor
    eta = betas[0] + betas[1] * np.sin(math.pi*x1 * x2) + betas[2]*((x3 - 0.5) ** 2) + betas[3] * x4 + betas[4] * x5

    if dist=="weibull":
        TT = (-np.log(u) / (lambda_ * np.exp(eta))) ** (1.0 / nu)
    elif dist=="gompertz":
        TT = (1.0 / nu) * np.log(1 - (nu * np.log(u)) / (lambda_ * np.exp(eta))) 
    elif dist== "loglogis":
        TT = ((1/u-1) ** (1.0 / nu)) * lambda_ * np.exp(eta)
    else:
        raise ValueError("dist must be either weibull, gompertz or loglogis")
    event_time = TT
    
    #calibrating censoring rates
    target_censor = crate
    theta = 0.1 # initial guess
    step= 0.1
    tol = 0.05
    booll = True
    while(booll):
        C = rng.exponential(1.0 / theta, size=nobs)
        censoring_ratio = np.mean(C<TT)
        if(censoring_ratio<target_censor):
            theta = theta *(1+step)
        else:
            theta = theta *(1-step)
        if(abs(censoring_ratio-target_censor)<tol):
            booll = False

    obs_time = np.where(C < event_time, C, event_time)
    event_ind = (C >= event_time).astype(int)

    df = pd.DataFrame(
        {
            "obs.time": obs_time,
            "event.ind": event_ind,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5
        }
    )

    return df
