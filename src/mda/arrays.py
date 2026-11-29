import numpy as np
from jaxtyping import Bool, Float, Int

Condition = Float[np.ndarray, "7"]
Conditions = Float[np.ndarray, "n 7"]
Rates = Float[np.ndarray, " n"]
Theta = Float[np.ndarray, " p"]  # Values for the additional parameters specified by LLM's output
PerModel = Float[np.ndarray, " m"]  # One value per model, in pool order: RSS, BIC, weight, ...
ParamCounts = Int[np.ndarray, " m"]  # Free parameters of each model, those with low < high (D20)
Queries = Float[np.ndarray, "q 7"]  # Query conditions, whose number differs from the data's
QueryRates = Float[np.ndarray, " q"]  # One rate per query condition
# Analysis (`mda.analysis`): one row per (world, seed) cell, one column per budget B
CellScores = Float[np.ndarray, "cells budgets"]  # nMSLE of each cell at each budget
CellPasses = Bool[np.ndarray, "cells budgets"]  # whether each cell passed at each budget
Curve = Float[np.ndarray, " budgets"]  # one value per budget: an aggregate or an interval bound
Resamples = Int[np.ndarray, "replicates worlds"]  # how often each world is drawn per replicate
