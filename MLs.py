from libs import *
MODEL_SEED = 42 # Global random seed for machine learning models

# =========================
# Linear Cox PH with Elastic Net
# =========================
def fit_Elastic(dat,l1_ratio=0.5, alpha=0):
    y = np.array(list(zip(dat["event.ind"].astype(bool), dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")
    alphas = [alpha] if alpha is not None else None
    model = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=alphas,n_alphas=1, fit_baseline_model=True)
    model.fit(X, y)
    return dict(model=model, l1_ratio=l1_ratio, alpha=alpha)

# =========================
# Random Survival Forest
# =========================
def fit_RF(dat, n_estimators=100, max_features=3, min_samples_leaf=1,n_jobs=7):
    """
    Random Survival Forest (sksurv)
    dat: pandas DataFrame with 'obs.time', 'event.ind', covariates
    """
    random_state = MODEL_SEED
    
    # Format survival data
    y = np.array(list(zip(dat["event.ind"].astype(bool), dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")
    model = RandomSurvivalForest(n_estimators=n_estimators,
                                 max_features=max_features,
                                 min_samples_leaf=min_samples_leaf,
                                 n_jobs=n_jobs,
                                 random_state=random_state)
    model.fit(X, y)
    return dict(model=model, max_features=model.max_features, min_samples_leaf=model.min_samples_leaf)

# =========================
# XGboost
# =========================
def fit_XG(dat, max_depth=6, min_child_weight=1, lr=0.3, gpu=False,
           subsample=0.5, colsample_bytree=1, test_size=0.2):
    """
    XGBoost Survival Cox with early stopping
    """
    random_state = MODEL_SEED
    
    time_ = dat["obs.time"].values.astype(float)
    event = dat["event.ind"].values.astype(bool)
    label = np.where(event, time_, -time_)      # censored -> negative
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")

    idx = np.arange(len(dat))
    tr, va = train_test_split(idx, test_size=test_size, random_state=MODEL_SEED)
    dtrain = DMatrix(X[tr], label=label[tr])
    dval = DMatrix(X[va], label=label[va])

    params = {
        'objective': 'survival:cox',
        'eval_metric': 'cox-nloglik',
        'max_depth': max_depth,
        'min_child_weight': min_child_weight,
        'learning_rate': lr,
        'tree_method': 'hist',
        'device': 'cpu',
        'subsample': subsample,
        'colsample_bytree': colsample_bytree,
        'seed': random_state,
    }
    model = xgb_train(params, dtrain, num_boost_round=1000,
                      evals=[(dtrain, 'train'), (dval, 'val')],
                      early_stopping_rounds=50, verbose_eval=False)

    return dict(model=model, max_depth=max_depth,
                min_child_weight=min_child_weight, lr=lr)


# =========================
# DeepSurv
# =========================
def fit_DeepSurv(dat, lr=1e-3, l2=0.0, dropout=0.1, val_frac=0.2, num_nodes=32, batch_size=256, epochs=100, verbose=False, gpu=True,
             actFun="Relu",num_layers=1):
    """
    DeepSurv via pycox
    """
    torch.manual_seed(MODEL_SEED)
    rng = np.random.default_rng(MODEL_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(MODEL_SEED)
    
    device = "cuda" if gpu and torch.cuda.is_available() else "cpu"

    y = np.array(list(zip(dat["event.ind"].astype(bool), dat["obs.time"])),
                 dtype=[("event", bool), ("time", float)])
    X = dat.drop(columns=["obs.time", "event.ind"]).values.astype("float32")

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=val_frac, random_state=42)

    # Convert data to tensors and move to device
    X_train_tensor = torch.tensor(X_train.copy()).to(device)
    X_val_tensor = torch.tensor(X_val.copy()).to(device)
    y_train_time_tensor = torch.tensor(y_train["time"].copy()).to(device)
    y_train_event_tensor = torch.tensor(y_train["event"].copy()).to(device)
    y_val_time_tensor = torch.tensor(y_val["time"].copy()).to(device)
    y_val_event_tensor = torch.tensor(y_val["event"].copy()).to(device)


    in_features = X.shape[1]
    num_nodes = [num_nodes] * num_layers
    activation=""
    if actFun == "Relu":
        activation = torch.nn.ReLU
    elif actFun == "Tanh":
        activation = torch.nn.Tanh
    elif actFun == "Selu":
        activation = torch.nn.SELU
    net = tt.practical.MLPVanilla(in_features, num_nodes, 1, batch_norm=False, dropout=dropout, activation=activation)
    net = net.to(device) # Move model to device
    optimizer = tt.optim.Adam(lr=lr, weight_decay=l2)
    model = CoxPH(net, optimizer)

    model.fit(X_train_tensor, (y_train_time_tensor, y_train_event_tensor),
              batch_size=batch_size,
              epochs=epochs,
              verbose=verbose,
              val_data=(X_val_tensor, (y_val_time_tensor, y_val_event_tensor)),
              callbacks=[tt.callbacks.EarlyStopping(patience=30)])

    return dict(model=model, lr=lr, l2=l2, dropout=dropout, num_nodes=num_nodes, batch_size=batch_size)


# =========================
# Integrated Fitting Function
# =========================
def fit(dat, mtype, **kwargs):
    if mtype == "RF":
        return fit_RF(dat, **kwargs)
    elif mtype == "XG":
        return fit_XG(dat, **kwargs)
    elif mtype == "DeepSurv":
        return fit_DeepSurv(dat, **kwargs)
    elif mtype == "Elastic":
        return fit_Elastic(dat, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {mtype}")
