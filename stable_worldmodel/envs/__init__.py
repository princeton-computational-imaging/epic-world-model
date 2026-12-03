from gymnasium.envs import registration


WORLDS = set()
DISCRETE_WORLDS = set()


def register(id, entry_point, discrete=False, **kwargs):
    registration.register(id=id, entry_point=entry_point, **kwargs)
    WORLDS.add(id)
    if discrete:
        DISCRETE_WORLDS.add(id)


##############
# CONTINUOUS #
##############

# register(
#     id="swm/ImagePositioning-v1",
#     entry_point="stable_worldmodel.envs.image_positioning:ImagePositioning",
# )

register(
    id='swm/PushT-v1',
    entry_point='stable_worldmodel.envs.pusht.env:PushT',
)

register(
    id='swm/SimplePointMaze-v0',
    entry_point='stable_worldmodel.envs.simple_point_maze:SimplePointMazeEnv',
)

register(
    id='swm/TwoRoom-v1',
    entry_point='stable_worldmodel.envs.two_room.env:TwoRoomEnv',
)

register(
    id='swm/OGBCube-v0',
    entry_point='stable_worldmodel.envs.ogbench.cube_env:CubeEnv',
)

register(
    id='swm/OGBScene-v0',
    entry_point='stable_worldmodel.envs.ogbench.scene_env:SceneEnv',
)

register(
    id='swm/OGBMaze-v0',
    entry_point='stable_worldmodel.envs.ogbench.maze_env:MazeEnv',
)

register(
    id='swm/PFRocketLanding-v0',
    entry_point='stable_worldmodel.envs.rocket_landing.pyflyt_rocketlanding:RocketLandingEnv',
)

register(
    id='swm/HumanoidDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.humanoid:HumanoidDMControlWrapper',
)

register(
    id='swm/CheetahDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.cheetah:CheetahDMControlWrapper',
)

register(
    id='swm/HopperDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.hopper:HopperDMControlWrapper',
)

register(
    id='swm/ReacherDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.reacher:ReacherDMControlWrapper',
)

register(
    id='swm/WalkerDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.walker:WalkerDMControlWrapper',
)

register(
    id='swm/AcrobotDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.acrobot:AcrobotDMControlWrapper',
)

register(
    id='swm/PendulumDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.pendulum:PendulumDMControlWrapper',
)

register(
    id='swm/CartpoleDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.cartpole:CartpoleDMControlWrapper',
)

register(
    id='swm/BallInCupDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.ball_in_cup:BallInCupDMControlWrapper',
)

register(
    id='swm/FingerDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.finger:FingerDMControlWrapper',
)

register(
    id='swm/ManipulatorDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.manipulator:ManipulatorDMControlWrapper',
)

register(
    id='swm/QuadrupedDMControl-v0',
    entry_point='stable_worldmodel.envs.dmcontrol.quadruped:QuadrupedDMControlWrapper',
)

register(
    id='swm/Piecewise-v0',
    entry_point='stable_worldmodel.envs.piecewise.piecewise_env:PiecewiseEnv',
)

_GYM_CONTROL = 'stable_worldmodel.envs.gymnasium_control'
register(
    id='swm/CartPoleControl-v1',
    entry_point=f'{_GYM_CONTROL}.cartpole:CartPoleWrapper',
    discrete=True,
)
register(
    id='swm/MountainCarControl-v0',
    entry_point=f'{_GYM_CONTROL}.mountain_car:MountainCarWrapper',
    discrete=True,
)
register(
    id='swm/MountainCarContinuousControl-v0',
    entry_point=f'{_GYM_CONTROL}.mountain_car:MountainCarContinuousWrapper',
)
register(
    id='swm/AcrobotControl-v1',
    entry_point=f'{_GYM_CONTROL}.acrobot:AcrobotWrapper',
    discrete=True,
)
register(
    id='swm/PendulumControl-v1',
    entry_point=f'{_GYM_CONTROL}.pendulum:PendulumWrapper',
)

_FETCH_ENTRY = 'stable_worldmodel.envs.gymnasium_robotics.fetch:FetchWrapper'

# Sparse reward + flattened Box obs (default; good for behavior cloning / simple SAC)
for _swm_id, _gym_id in [
    ('swm/FetchReach-v3', 'FetchReach-v4'),
    ('swm/FetchPush-v3', 'FetchPush-v4'),
    ('swm/FetchSlide-v3', 'FetchSlide-v4'),
    ('swm/FetchPickAndPlace-v3', 'FetchPickAndPlace-v4'),
]:
    register(id=_swm_id, entry_point=_FETCH_ENTRY, kwargs={'env_id': _gym_id})

# Dense reward + flattened Box obs (standard SAC with shaped reward)
for _swm_id, _gym_id in [
    ('swm/FetchReachDense-v3', 'FetchReachDense-v4'),
    ('swm/FetchPushDense-v3', 'FetchPushDense-v4'),
    ('swm/FetchSlideDense-v3', 'FetchSlideDense-v4'),
    ('swm/FetchPickAndPlaceDense-v3', 'FetchPickAndPlaceDense-v4'),
]:
    register(id=_swm_id, entry_point=_FETCH_ENTRY, kwargs={'env_id': _gym_id})

# Sparse reward + Dict obs (observation/achieved_goal/desired_goal preserved)
# Required by goal-conditioned algorithms such as SB3's HerReplayBuffer.
for _swm_id, _gym_id in [
    ('swm/FetchReachDict-v3', 'FetchReach-v4'),
    ('swm/FetchPushDict-v3', 'FetchPush-v4'),
    ('swm/FetchSlideDict-v3', 'FetchSlide-v4'),
    ('swm/FetchPickAndPlaceDict-v3', 'FetchPickAndPlace-v4'),
]:
    register(
        id=_swm_id,
        entry_point=_FETCH_ENTRY,
        kwargs={'env_id': _gym_id, 'flatten': False},
    )

############
# DISCRETE #
############


register(
    id='swm/PushT-Discrete-v1',
    entry_point='stable_worldmodel.envs.pusht:PushTDiscrete',
    discrete=True,
)

for _swm_id, _entry in [
    (
        'swm/CraftaxPixels-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxPixelsWrapper',
    ),
    (
        'swm/CraftaxSymbolic-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxSymbolicWrapper',
    ),
    (
        'swm/CraftaxClassicPixels-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxClassicPixelsWrapper',
    ),
    (
        'swm/CraftaxClassicSymbolic-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxClassicSymbolicWrapper',
    ),
]:
    register(id=_swm_id, entry_point=_entry, discrete=True)

try:
    from stable_worldmodel.envs import ale  # noqa: F401
except ImportError:
    pass


######################
# POMDP RESEARCH ENVS #
######################
# Ported from the pre-refactor research branch (dev). Discrete-action
# ids register natively with discrete=True (default eval path uses
# CategoricalCEMSolver); selected ids keep a `-Continuous-v0` twin that
# routes through the simplex-relaxed factory so results obtained with
# continuous CEM on relaxed actions stay reproducible.

# --- CarRacing ---

register(
    id='swm/CarRacing-v0',
    entry_point='stable_worldmodel.envs.car_racing.env:CarRacingEnv',
    max_episode_steps=1000,
)

register(
    id='swm/CarRacing-Discrete-v0',
    entry_point='stable_worldmodel.envs.car_racing.env:CarRacingEnv',
    discrete=True,
    max_episode_steps=1000,
    kwargs={'continuous': False},
)

# --- LabMaze ---

register(
    id='swm/LabMaze-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=400,
)

register(
    id='swm/LabMaze-Continuous-v0',
    entry_point='stable_worldmodel.wrapper.discrete:make_simplex_relaxed_labmaze',
    max_episode_steps=400,
)

register(
    id='swm/LabMaze-Large-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=600,
    kwargs={'height': 17, 'width': 17, 'max_rooms': 6},
)

register(
    id='swm/LabMaze-Colored-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=400,
    kwargs={'wall_coloring': 'per_wall'},
)

register(
    id='swm/LabMaze-Large-Colored-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=600,
    kwargs={
        'height': 17,
        'width': 17,
        'max_rooms': 6,
        'wall_coloring': 'per_wall',
    },
)

register(
    id='swm/LabMaze-Large-Far-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=600,
    kwargs={
        'height': 17,
        'width': 17,
        'max_rooms': 6,
        'spawn_goal_strategy': 'farthest',
    },
)

register(
    id='swm/LabMaze-Large-Far-Continuous-v0',
    entry_point='stable_worldmodel.wrapper.discrete:make_simplex_relaxed_labmaze',
    max_episode_steps=600,
    kwargs={
        'height': 17,
        'width': 17,
        'max_rooms': 6,
        'spawn_goal_strategy': 'farthest',
    },
)

register(
    id='swm/LabMaze-Large-Far-Gradient-v0',
    entry_point='stable_worldmodel.envs.labmaze.env:LabMazeEnv',
    discrete=True,
    max_episode_steps=600,
    kwargs={
        'height': 17,
        'width': 17,
        'max_rooms': 6,
        'spawn_goal_strategy': 'farthest',
        'wall_coloring': 'gradient',
    },
)

# --- OGBench visual mazes / scene ---

register(
    id='swm/OGBVisualScene-v0',
    entry_point='stable_worldmodel.envs.ogbench.visual_scene_env:VisualSceneEnv',
    max_episode_steps=1000,
)

register(
    id='swm/OGBVisualMediumPointMaze-v0',
    entry_point='stable_worldmodel.envs.ogbench.visual_locomaze_env:VisualPointMazeEnv',
    max_episode_steps=1000,
    kwargs={'maze_type': 'medium'},
)

register(
    id='swm/OGBVisualLargePointMaze-v0',
    entry_point='stable_worldmodel.envs.ogbench.visual_locomaze_env:VisualPointMazeEnv',
    max_episode_steps=1000,
    kwargs={'maze_type': 'large'},
)

register(
    id='swm/OGBVisualGiantPointMaze-v0',
    entry_point='stable_worldmodel.envs.ogbench.visual_locomaze_env:VisualPointMazeEnv',
    max_episode_steps=1000,
    kwargs={'maze_type': 'giant'},
)

_VISUAL_LOCOMAZE_ENTRY = (
    'stable_worldmodel.envs.ogbench.visual_locomaze_env:VisualLocoMazeEnv'
)

register(
    id='swm/OGBVisualMediumAntMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=1000,
    kwargs={'loco_env_type': 'ant', 'maze_type': 'medium'},
)

register(
    id='swm/OGBVisualLargeAntMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=1000,
    kwargs={'loco_env_type': 'ant', 'maze_type': 'large'},
)

register(
    id='swm/OGBVisualGiantAntMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=1000,
    kwargs={'loco_env_type': 'ant', 'maze_type': 'giant'},
)

register(
    id='swm/OGBVisualMediumHumanoidMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=2000,
    kwargs={'loco_env_type': 'humanoid', 'maze_type': 'medium'},
)

register(
    id='swm/OGBVisualLargeHumanoidMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=2000,
    kwargs={'loco_env_type': 'humanoid', 'maze_type': 'large'},
)

register(
    id='swm/OGBVisualGiantHumanoidMaze-v0',
    entry_point=_VISUAL_LOCOMAZE_ENTRY,
    max_episode_steps=4000,
    kwargs={'loco_env_type': 'humanoid', 'maze_type': 'giant'},
)

# --- RoboCasa NavigateKitchen ---
# robocasa/robosuite are not part of this repo's main environment (they
# hard-pin `mujoco==3.3.1` / `numpy==2.2.5` at import time) — the entry
# point string keeps the import lazy until `gym.make(...)` actually
# instantiates the env, so registering here is always safe. See
# `docs/guides/robocasa.md` for the dedicated venv needed to run it.

register(
    id='swm/RoboCasaNavigateKitchen-v0',
    entry_point='stable_worldmodel.envs.robocasa_kitchen.env:RoboCasaNavigateKitchenEnv',
    max_episode_steps=500,
    kwargs={'split': 'target'},
)

register(
    id='swm/RoboCasaNavigateKitchenPretrain-v0',
    entry_point='stable_worldmodel.envs.robocasa_kitchen.env:RoboCasaNavigateKitchenEnv',
    max_episode_steps=500,
    kwargs={'split': 'pretrain'},
)
