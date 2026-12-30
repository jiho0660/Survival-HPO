from evals import *

TUNER_SEED = 42 # Global tuner seed

# ------------------------
# Grid Search Tuner
# ------------------------
import itertools

def grid_tuner(dat, mtype, measure, val_type, ratio=0.8, kk=5):
    # Hyperparameter grids
    if mtype == "RF":
        num_col = dat.shape[1] - 2 # number of columns
        max_min_diff = num_col - 1
        step = int(np.ceil(max_min_diff / 5)) if num_col > 5 else 1
        max_features_seq = np.arange(1,num_col+1,step) # integer
        min_samples_leaf_seq = [1,3,5,6,8,10,12,13,15] # integer
        param_grid = list(itertools.product(max_features_seq,min_samples_leaf_seq))
    elif mtype == "XG":
        lr_seq = np.logspace(-2, -0.5, num=3)
        max_depth_seq = [3,8,12,20] # integer
        min_child_weight_seq = [1,5,8,15] # integer
        param_grid = list(itertools.product(lr_seq,max_depth_seq,min_child_weight_seq))
    elif mtype == "DeepSurv":
        lr_seq = np.logspace(-5, -2, num=2)           # (1e-5 ~ 1e-2)
        l2_seq = np.logspace(-5, -1, num=2)           # (1e-5 ~ 1e-1)
        drop_seq = [0.1, 0.5]
        num_nodes_seq = [12,70,128] # integer
        batch_size_seq = [12,256] # integer
        param_grid = list(itertools.product(lr_seq, l2_seq, drop_seq, num_nodes_seq, batch_size_seq))
    elif mtype == "Elastic":
        l1_ratio_seq = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
        alpha_seq = [0.001,0.01,0.1,1,10]
        param_grid = list(itertools.product(l1_ratio_seq,alpha_seq))

    results = []

    for params in param_grid:
        if mtype == "RF":
            param_dict = {"max_features": params[0], "min_samples_leaf": params[1]}
        elif mtype == "XG":
            param_dict = {"lr": params[0], "max_depth": params[1], "min_child_weight": params[2]}
        elif mtype == "DeepSurv":
            param_dict = {"lr": params[0], "l2": params[1], "dropout": params[2], "num_nodes": params[3],"batch_size": params[4]}
        elif mtype == "Elastic":
            param_dict = {"l1_ratio": params[0], "alpha": params[1]}

        perf = validation(vmethod=val_type, k=kk, ratio=ratio, params=param_dict,
                          dat=dat, mtype=mtype, measure=measure)
        results.append((params, perf))

    # Select best
    if measure.lower() == "bs" or measure.lower() == "ibs":
        best_params, best_perf = min(results, key=lambda x: x[1])
    else:
        best_params, best_perf = max(results, key=lambda x: x[1])

    # Convert best_params to dict (all model types)
    if mtype == "RF":
        best_dict = {"max_features": int(best_params[0]),
                    "min_samples_leaf": int(best_params[1]),
                    "perf": best_perf}
    elif mtype == "XG":
        best_dict = {"lr": best_params[0],
                    "max_depth": int(best_params[1]),
                    "min_child_weight": int(best_params[2]),
                    "perf": best_perf}
    elif mtype == "DeepSurv":
        best_dict = {"lr": best_params[0],
                    "l2": best_params[1],
                    "dropout": best_params[2],
                    "num_nodes": int(best_params[3]),
                    "batch_size": int(best_params[4]),
                    "perf": best_perf}
    elif mtype == "Elastic":
        best_dict = {"l1_ratio": best_params[0],
                    "alpha": best_params[1],
                    "perf": best_perf}

    return best_dict

# ------------------------
# Random Search Tuner
# ------------------------
import random

def random_search_tuner(dat, mtype, measure, val_type, n_iter=45, ratio=0.8, kk=5):

    seed_to_use = TUNER_SEED
    rng = np.random.default_rng(seed_to_use)
    
    results = []
    # Define hyperparameter ranges
    if mtype == "RF":
        num_col = dat.shape[1] - 2
        hp_space = {
            "max_features": ("int", 1, num_col),
            "min_samples_leaf": ("int", 1, 15)
        }
    elif mtype == "XG":
        hp_space = {
            "lr": ("logfloat", 0.01,10**-0.5),
            "max_depth": ("int", 3, 20),
            "min_child_weight": ("int", 1, 15)
        }
    elif mtype == "DeepSurv":
        hp_space = {
            "lr": ("logfloat", 0.00001, 0.01),     # log scale
            "l2": ("logfloat", 0.00001, 0.1),
            "dropout": ("float", 0.1, 0.5),
            "num_nodes": ("int", 12,128),
            "batch_size": ("int", 12,256)
        }
    elif mtype == "Elastic":
        hp_space = {
            "l1_ratio": ("logfloat", 0.1, 0.9),
            "alpha": ("logfloat", 1e-3, 1e2)
        }

    def sample_param(param_def):
        ptype, low, high = param_def if param_def[0] != "choice" else (param_def[0], param_def[1], None)
        if ptype == "int":
            return int(rng.integers(low, high+1))
        elif ptype == "float":
            return rng.uniform(low, high)
        elif ptype == "logfloat":
            return 10**rng.uniform(np.log10(low), np.log10(high))
        elif ptype == "choice":
            return rng.choice(low)

    # Randomly sample n_iter parameter sets
    ii = 0
    for _ in range(n_iter):
        params = {k: sample_param(v) for k,v in hp_space.items()}
        perf = validation(vmethod=val_type, k=kk, ratio=ratio,
                          params=params, dat=dat, mtype=mtype, measure=measure)
        results.append((params, perf))

    # Select best
    if measure.lower() in ["bs", "ibs"]:
        best_params, best_perf = min(results, key=lambda x: x[1])
    else:
        best_params, best_perf = max(results, key=lambda x: x[1])

    best_dict = best_params.copy()
    best_dict["perf"] = best_perf

    return best_dict


# ------------------------
# Genetic Algorithm Tuner
# ------------------------
import numpy as np
from geneticalgorithm import geneticalgorithm as ga

import io
import os
from contextlib import redirect_stdout

def ga_tuner(dat, mtype, measure, val_type, n_iter=6, ratio=0.8, kk=5):

    seed_to_use = TUNER_SEED
    np.random.seed(seed_to_use)
    
    # ----- var type and range -----
    if mtype == "RF": # max_features min_samples_leaf n_estimator
        num_col = dat.shape[1] - 2
        varbound = np.array([[1, num_col], [1, 15]])
        vartype=np.array([['int'],['int']])
    elif mtype == "XG": #lr max_depth min_child_weight
        varbound = np.array([[-2, -0.5], [3, 20], [1, 15]])
        vartype=np.array([["real"],['int'],['int']])
    elif mtype == "Elastic":
        varbound = np.array([[-1, -0.05], [-3, 2]])
        vartype = ["real", "real"]
        vartype=np.array([['real'],['real']])
    elif mtype == "DeepSurv":
        varbound = np.array([
            [-5, -2],   # lr
            [-5, -1],   # l2
            [0.1, 0.5], # dropout
            [12, 128],   # num_nodes index
            [12, 256]   # batch_size index
        ])
        vartype=np.array([["real"],["real"],["real"],['int'],['int']])
    else:
        raise ValueError(f"Unknown model type: {mtype}")

    # ----- fitness -----
    def fitness_function(x):
        if mtype == "RF":
            params = {"max_features": int(x[0]), "min_samples_leaf": int(x[1])}
        elif mtype == "XG":
            params = {"lr": 10**x[0], "max_depth": int(x[1]),
                      "min_child_weight": int(x[2])}
        elif mtype == "Elastic":
            params = {"l1_ratio": 10**x[0], "alpha": 10**x[1]}
        elif mtype == "DeepSurv":
            params = {
                "lr": 10**x[0],
                "l2": 10**x[1],
                "dropout": x[2],
                "num_nodes": int(round(x[3])),
                "batch_size": int(round(x[4]))}

        perf = validation(
            vmethod=val_type, k=kk, ratio=ratio,
            params=params, dat=dat, mtype=mtype, measure=measure)

        # minimize metric vs maximize metric
        if measure.lower() in ["bs", "ibs"]:
            return perf
        else:
            return -perf

    # ----- GA execution -----
    algorithm_param = {
        'max_num_iteration': n_iter,
        'population_size': 10,
        'mutation_probability': 0.1,
        'elit_ratio': 0.1,
        'crossover_probability': 0.5,
        'parents_portion': 0.3,
        'crossover_type': 'uniform',
        'max_iteration_without_improv': None
    }

    model = ga(
        function=fitness_function,
        dimension=len(varbound),
        variable_type_mixed=vartype,
        variable_boundaries=varbound,
        algorithm_parameters=algorithm_param,
        function_timeout = 500,
        convergence_curve = False,
        progress_bar = False
    )
    with open(os.devnull, 'w') as f, redirect_stdout(f):
        model.run()

    # ----- results -----
    best_x = model.best_variable

    if mtype == "RF":
        best_params = {"max_features": int(best_x[0]),
                       "min_samples_leaf": int(best_x[1])}
    elif mtype == "XG":
        best_params = {"lr": 10**best_x[0],
                       "max_depth": int(best_x[1]),
                       "min_child_weight": int(best_x[2])}
    elif mtype == "Elastic":
        best_params = {"l1_ratio": 10**best_x[0], "alpha": 10**best_x[1]}
    elif mtype == "DeepSurv":
        best_params = {"lr": 10**best_x[0],
                       "l2": 10**best_x[1],
                       "dropout": best_x[2],
                       "num_nodes": int(round(best_x[3])),
                       "batch_size": int(round(best_x[4]))}

    # perfermance
    if measure.lower() in ["bs", "ibs"]:
        best_perf = model.best_function
    else:
        best_perf = -model.best_function

    best_params["perf"] = best_perf
    return best_params




# ------------------------
# Bayesian Optimization Tuner
# ------------------------
def bayes_tuner(dat, mtype, measure, val_type, ratio=0.8, kk=5):
    seed_to_use = TUNER_SEED
        
    int_params = {
        "RF": ["max_features", "min_samples_leaf"],
        "XG": ["max_depth", "min_child_weight"],
        "DeepSurv": ["num_nodes","batch_size"],
        "Elastic": []
    }

    def objective(**kwargs):
        # parameter transform
        params = {
            k: int(round(v)) if k in int_params.get(mtype, []) else v
            for k, v in kwargs.items()
        }

        # log scaled lr, l2, alpha
        if mtype in ["DeepSurv","XG","Elastic"]:
            for key in ["lr", "l2", "alpha","sigma","l1_ratio"]:
                if key in params:
                    params[key] = 10**params[key]

        perf = validation(
            vmethod=val_type, k=kk, ratio=ratio,
            params=params, dat=dat, mtype=mtype, measure=measure
        )
        return -perf if measure.lower() in ["bs", "ibs"] else perf

    # ----- variable range -----
    if mtype == "RF":
        num_col = dat.shape[1] - 2
        pbounds = {"max_features": (1, num_col), "min_samples_leaf": (1, 15)}
    elif mtype == "XG":
        pbounds = {
            "lr": (-2, -0.5),  # log scale: 10^-2 ~ 0.3
            "max_depth": (3, 20),
            "min_child_weight": (1, 15)
        }
    elif mtype == "DeepSurv":
        pbounds = {
            "lr": (-5, -2),  # log scale 1e-5 ~ 1e-2
            "l2": (-5, -1),  # log scale 1e-5 ~ 1e-1
            "dropout": (0.1, 0.5),
            "num_nodes": (12,128),
            "batch_size": (12,256)
        }
    elif mtype == "Elastic":
        pbounds = {"l1_ratio": (-1, -0.05), "alpha": (-3, 2)}  # log scale 1e-3 ~ 1e2

    # ----- Bayesian Optimization execution -----
    try:
        from bayes_opt import BayesianOptimization
        optimizer = BayesianOptimization(
            f=objective,
            pbounds=pbounds,
            random_state=seed_to_use,
            verbose=0
        )
        optimizer.maximize(init_points=20, n_iter=25)
        best = optimizer.max
        best_params = best["params"]

        # log scale to original
        log_keys = []
        if mtype in ["DeepSurv"]:
            log_keys = ["lr", "l2"]
        elif mtype == "Elastic":
            log_keys = ["alpha", "l1_ratio"]
        elif mtype == "XG":
            log_keys = ["lr"]

        for key in log_keys:
            if key in best_params:
                best_params[key] = 10**best_params[key]

        # num_nodes, batch_size, num_layers
        if mtype in ["DeepSurv"]:
            best_params["num_nodes"] = int(round(best_params["num_nodes"]))
            best_params["batch_size"] = int(round(best_params["batch_size"]))
        if mtype in ["RF"]:
            best_params["max_features"] = int(round(best_params["max_features"]))
            best_params["min_samples_leaf"] = int(round(best_params["min_samples_leaf"]))
        if mtype in ["XG"]:
            best_params["max_depth"] = int(round(best_params["max_depth"]))
            best_params["min_child_weight"] = int(round(best_params["min_child_weight"]))

        best_perf = -best["target"] if measure.lower() in ["bs", "ibs"] else best["target"]
        best_params["perf"] = best_perf


        return best_params
    except ImportError:
        print("BayesianOptimization not available. Skipping BO tuning.")
        return {"error": "BayesianOptimization not installed"}

# ------------------------
# Default Settings
# ------------------------
def get_default_params(mtype):
    if mtype == "Elastic":
        return {"l1_ratio": 0.5, "alpha": 0}
    elif mtype == "DeepSurv":
        return {"lr": 1e-3, "l2": 0.0, "dropout": 0.1, "num_nodes": 32, "batch_size": 256}
    elif mtype == "RF":
        return {"max_features": 3, "min_samples_leaf": 1}
    elif mtype == "XG":
        return {"lr": 0.3, "max_depth": 6, "min_child_weight": 1}
    else:
        raise ValueError(f"Unknown model type: {mtype}")
    
def defaultt(dat, mtype, measure, val_type, ratio=0.8, kk=5):
    params = get_default_params(mtype)
    perf = validation(vmethod=val_type,
        k=kk,
        ratio=ratio,
        params=params,
        dat=dat,
        mtype=mtype,
        measure=measure)

    return {**params, "perf": perf}


# ------------------------
# Integrated Tuner Function
# ------------------------
def tune_int(dat, mtype, tune_type, measure, val_type, ratio=0.75, kk=5):
    start_time = time.time()

    # 1. 기존 방식대로 HPO 알고리즘 수행 (GS, RS, GA, BO)
    if tune_type == "GS":
        raw_result = grid_tuner(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
    elif tune_type == "RS":
        raw_result = random_search_tuner(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
    elif tune_type == "GA":
        raw_result = ga_tuner(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
    elif tune_type == "BO":
        raw_result = bayes_tuner(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
    elif tune_type == "Default":
        result = defaultt(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
        return {"result": result, "raw_result": result.copy(),
        "default_selected": True, "time_diff": time.time() - start_time}
    else:
        raise ValueError("tune_type must be one of ['GS','RS','GA','BO','Default']")

    # 2. 디폴트 성능 평가 (만약 반복당 1회 공유된 값이 없다면 여기서 평가)
    def_res = defaultt(dat, mtype, measure, val_type, ratio=ratio, kk=kk)
    default_perf = def_res["perf"]


    # 3. 사후 선택(Post-Selection) 및 동점 처리 로직
    hpo_perf = raw_result["perf"]
    is_lower_better = measure.lower() in ["bs", "ibs"]

    default_selected = False

    if is_lower_better:
        # BS 계열은 낮을수록 좋음
        if (default_perf <= hpo_perf):
            # 디폴트가 더 좋거나 동점인 경우
            default_selected = True
    else:
        # AUC, C-index, IPA 등은 높을수록 좋음
        if (default_perf >= hpo_perf):
            # 디폴트가 더 좋거나 동점인 경우
            default_selected = True

    # 4. 결과 dict 구성
    final_result = raw_result.copy() # shallow copy
    if default_selected:
        # 디폴트 설정값으로 덮어쓰되, 필요시 파라미터도 default로 교체
        # (Default 파라미터는 각 모델별 기본값 사용)
        default_params = get_default_params(mtype) # 디폴트 파라미터 반환 함수
        final_result.update(default_params)
        final_result["perf"] = default_perf

    return {"result": final_result, "raw_result": raw_result,
        "default_selected": default_selected,
        "time_diff": time.time() - start_time}
