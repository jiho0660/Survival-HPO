from MLs import *

# ==========================
# Prediction helper
# ==========================
def xg_margin(model, X):
    d = DMatrix(X)
    return model.predict(d, output_margin=True,
                         iteration_range=(0, model.num_boosted_rounds())).astype(np.float64)

def basehaz(model, dat, mtype):
    """Compute Baseline Cumulative Hazard using Breslow Estimator."""
    y = np.array(list(zip(dat["event.ind"].astype(bool), dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")

    if mtype == "XG":
        eta = xg_margin(model, X)  # eta=linear prediction
        eta = eta.astype(np.float64)
        risk_scores = np.exp(eta)

    else:
        raise ValueError("mtype must be 'XG'")

    df = pd.DataFrame({
        "time": y["time"],
        "event": y["event"],
        "risk": risk_scores
    }).sort_values(by="time")

    event_times = np.sort(df.loc[df["event"], "time"].unique())

    cum_hazard = []
    total_hazard = 0.0
    for t in event_times:
        d_j = np.sum((df["time"] == t) & (df["event"]))
        at_risk = df.loc[df["time"] >= t, "risk"]
        total_hazard += d_j / np.sum(at_risk)
        cum_hazard.append(total_hazard)

    return pd.DataFrame({"time": event_times, "cumhaz": cum_hazard})


def pred_surv(model, dat, train_dat, mtype, ttime=None, num_durations=None):
    """Predict survival probability at time tt"""
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32") # Coerced to Numpy Array
    preds=None
    if ttime is None:
        ttime = np.median(dat["obs.time"])
    if mtype == "RF" or mtype == "Elastic":
        surv_fn = model.predict_survival_function(X)
        preds = np.array([fn(ttime) for fn in surv_fn])
    elif mtype == "XG":
        # 1️⃣ baseline cumulative hazard
        basehaz_df = basehaz(model=model, dat=train_dat, mtype=mtype)
        basehaz_df = basehaz_df.sort_values("time")
        # 2️⃣ cumulative hazards closest to ttime
        idx = np.argmin(np.abs(basehaz_df["time"].values - ttime))
        H0_t = basehaz_df["cumhaz"].iloc[idx]
        # 3️⃣ risk score extraction
        eta = xg_margin(model, X).astype(np.float64) #eta=linear prediction
        risks = np.exp(eta)
        # 4️⃣ individual survival probability
        preds = np.exp(-H0_t * risks)
    elif mtype == "DeepSurv":
        # Convert data to tensor and move to device before prediction
        device = next(model.net.parameters()).device # Get device from model parameters
        X_tensor = torch.tensor(X).to(device)
        # Compute baseline hazards before prediction
        model.compute_baseline_hazards()
        surv = model.predict_surv_df(X_tensor) # time by samples
        times = surv.index.values
        idx = np.argmin(np.abs(times - ttime))
        preds = surv.iloc[idx].values
    else:
        raise ValueError(f"Unknown mtype {mtype}")
    return preds


def pred_risk(model, dat,train_dat, mtype):
    """Predict risk score"""
    # data: dataframe
    # X: ndarray
    y = np.array(list(zip(dat["event.ind"].astype(bool), dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")
    risks = None
    if mtype=="RF" or mtype=="Elastic":
        risks = model.predict(X)
    elif mtype == "XG":
        eta = xg_margin(model, X).astype(np.float64) #eta=linear prediction
        risks = np.exp(eta)
    elif mtype=="DeepSurv":
        # Convert data to tensor and move to device before prediction
        device = next(model.net.parameters()).device # Get device from model parameters
        X_tensor = torch.tensor(X).to(device)
        # Compute baseline hazards before prediction
        model.compute_baseline_hazards()
        risks = model.predict(X_tensor,numpy=True).flatten() # Flatten the output
    else:
        raise ValueError(f"Unknown mtype {mtype}")
    return risks
