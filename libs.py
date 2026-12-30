import warnings
from random import sample
import tqdm
import numpy as np
import pandas as pd
import xgboost as xgb
from sksurv.ensemble import RandomSurvivalForest
from sksurv.svm import FastSurvivalSVM
from sksurv.svm import FastKernelSurvivalSVM
from sksurv.metrics import concordance_index_censored, brier_score, cumulative_dynamic_auc
from xgboost import XGBModel, DMatrix, train as xgb_train
from pycox.models import CoxPH
from sklearn.model_selection import KFold, train_test_split
import torchtuples as tt
import torch
#from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import time
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid
from geneticalgorithm import geneticalgorithm as ga
import pickle
from bayes_opt import BayesianOptimization
from bayes_opt import acquisition
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.preprocessing import OneHotEncoder
from pycox.models import DeepHit
from pycox.models import DeepHitSingle
from pycox.models.loss import NLLLogistiHazardLoss
from pycox.models.utils import pad_col
from pycox.evaluation import EvalSurv
from sksurv.metrics import integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
