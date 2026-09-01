from preds import *

# ==========================
# Evaluation
# ==========================

def eval_AUC(model, train_dat,test_dat, mtype, ttime=None):
    test_dat = test_dat[test_dat["obs.time"] <= np.max(train_dat['obs.time'])].copy()
    y_train = np.array(list(zip(train_dat["event.ind"].astype(bool), train_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    y_test = np.array(list(zip(test_dat["event.ind"].astype(bool), test_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    ttime = np.median(train_dat["obs.time"]) if ttime is None else ttime
    preds = pred_risk(model=model, dat=test_dat,train_dat=train_dat, mtype=mtype)
    auc, _ = cumulative_dynamic_auc(survival_train=y_train, survival_test=y_test, estimate=preds, times=[ttime])
    return auc[0]


def eval_BS(model, train_dat,test_dat, mtype, ttime=None):
    test_dat = test_dat[test_dat["obs.time"] <= np.max(train_dat['obs.time'])].copy()
    y_train = np.array(list(zip(train_dat["event.ind"].astype(bool), train_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    y_test = np.array(list(zip(test_dat["event.ind"].astype(bool), test_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    ttime = np.median(train_dat["obs.time"]) if ttime is None else ttime
    preds = pred_surv(model=model, dat=test_dat, train_dat=train_dat, mtype=mtype, ttime=ttime)
    score = brier_score(survival_train=y_train, survival_test=y_test, estimate=preds, times=[ttime])[1][0]
    return score

def eval_C(model, train_dat,test_dat, mtype):
    y = np.array(list(zip(test_dat["event.ind"].astype(bool), test_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    risk = pred_risk(model=model, dat=test_dat,train_dat=train_dat, mtype=mtype)
    cidx = concordance_index_censored(y["event"], y["time"], risk)[0]
    return cidx

def eval_IPA(model, train_dat,test_dat, mtype, ttime=None):
    test_dat = test_dat[test_dat["obs.time"] <= np.max(train_dat['obs.time'])].copy()
    # structured array for scikit-surv
    y_train = np.array(list(zip(train_dat["event.ind"].astype(bool), train_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    y_test = np.array(list(zip(test_dat["event.ind"].astype(bool), test_dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = test_dat.drop(columns=["obs.time", "event.ind"]) # dataframe

    # median time
    ttime = np.median(train_dat["obs.time"]) if ttime is None else ttime

    # -----------------------
    # 1) Model Brier Score
    # -----------------------
    preds_model = pred_surv(model=model, dat=test_dat, train_dat=train_dat, mtype=mtype, ttime=ttime)
    BS_model = brier_score(survival_train=y_train, survival_test=y_test, estimate=preds_model, times=[ttime])[1][0]

    # -----------------------
    # 2) Null Brier Score (Kaplan-Meier)
    # -----------------------
    time_grid, km_surv = kaplan_meier_estimator(y_test["event"], y_test["time"])

    idx = np.argmin(np.abs(time_grid - ttime))
    surv_null_t = km_surv[idx]

    preds_null = np.full_like(preds_model, fill_value=surv_null_t)
    BS_null = brier_score(survival_train=y_train, survival_test=y_test, estimate=preds_null, times=[ttime])[1][0]

    # -----------------------
    # 3) IPA
    # -----------------------
    IPA = 1 - BS_model / BS_null
    return IPA

def evall(model, train_dat,test_dat, mtype, measure, ttime=None):
    if measure == "AUC":
        return eval_AUC(model=model, train_dat=train_dat,test_dat=test_dat, mtype=mtype, ttime=ttime)
    elif measure == "BS":
        return eval_BS(model=model, train_dat=train_dat,test_dat=test_dat, mtype=mtype, ttime=ttime)
    elif measure == "C":
        return eval_C(model=model, train_dat=train_dat,test_dat=test_dat, mtype=mtype)
    elif measure == "IPA":
        return eval_IPA(model=model, train_dat=train_dat,test_dat=test_dat, mtype=mtype, ttime=ttime)
    else:
        raise ValueError(f"Unknown measure type: {measure}")



# ------------------------
# Holdout Validation
# ------------------------
def holdout_perf(ratio, params, dat, mtype, measure):
    """
    Holdout estimator of test performance
    ratio: train ratio
    params: hyperparameters dict
    dat: dataframe
    mtype: "RF", "XG", "Deep"
    measure: "AUC", "BS", "C"
    """
    train_dat, test_dat = train_test_split(dat, train_size=ratio, random_state=42)

    model = fit(train_dat, mtype, **params)["model"]
    score = evall(model, train_dat,test_dat, mtype, measure)

    return score


# ------------------------
# K-fold Cross Validation
# ------------------------
def cv_k(k, params, dat, mtype, measure):
    """
    k-fold cross validation performance
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scores = []

    for train_idx, test_idx in kf.split(dat):
        train_dat, test_dat = dat.iloc[train_idx], dat.iloc[test_idx]
        model = fit(train_dat, mtype, **params)["model"]
        score = evall(model, train_dat,test_dat, mtype, measure)
        scores.append(score)

    return np.mean(scores)


# ------------------------
# Validation wrapper
# ------------------------
def validation(vmethod, params, dat, mtype, measure, k=5, ratio=0.8):
    if vmethod == "holdout":
        return holdout_perf(ratio, params, dat, mtype, measure)
    elif vmethod == "cv":
        return cv_k(k, params, dat, mtype, measure)
    else:
        raise ValueError("vmethod must be 'holdout' or 'cv'")