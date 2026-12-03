"""Pluggable planning cost layer for stable world models.

Decouples the planning cost from the world model: a ``ShootingCostEvaluator`` composes
any model exposing the ``Dynamics`` surface (``encode``/``rollout``) with a
swappable ``Objective``, and duck-types as the ``Costable`` the solvers expect.
"""

from stable_worldmodel.planning.evaluator import (
    ExploringCostEvaluator,
    ShootingCostEvaluator,
    default_goal_encode,
)
from stable_worldmodel.planning.objective import (
    BasePoseCost,
    ControlPenalty,
    ExplorationCost,
    GoalMSE,
    StepsToGoCost,
    StepsToGoHead,
    WeightedSum,
    load_steps_to_go_head,
    make_goal_mse_basepose,
    make_steps_to_go_hybrid,
)

# The planning algorithms live in the ``solver`` subpackage; re-export them here
# so ``from stable_worldmodel.planning import CEMSolver`` works alongside
# ``from stable_worldmodel.planning.solver import CEMSolver``.
from stable_worldmodel.planning.solver import (
    CategoricalCEMSolver,
    CEMSolver,
    GradientSolver,
    ICEMSolver,
    LagrangianSolver,
    MPPISolver,
    PGDSolver,
    PredictiveSamplingSolver,
    Solver,
)

# Re-exported from stable_worldmodel.protocols (their canonical home) so that
# ``from stable_worldmodel.planning import Objective, Dynamics`` keeps working.
from stable_worldmodel.protocols import (
    Constrainable,
    Costable,
    Dynamics,
    Objective,
)

__all__ = [
    'BasePoseCost',
    'CEMSolver',
    'CategoricalCEMSolver',
    'Constrainable',
    'ControlPenalty',
    'Costable',
    'Dynamics',
    'ExplorationCost',
    'ExploringCostEvaluator',
    'GoalMSE',
    'GradientSolver',
    'ICEMSolver',
    'LagrangianSolver',
    'MPPISolver',
    'Objective',
    'PGDSolver',
    'PredictiveSamplingSolver',
    'ShootingCostEvaluator',
    'Solver',
    'StepsToGoCost',
    'StepsToGoHead',
    'WeightedSum',
    'default_goal_encode',
    'load_steps_to_go_head',
    'make_goal_mse_basepose',
    'make_steps_to_go_hybrid',
]
