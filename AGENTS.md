# 1. Project overview

This repository is a pure-Python collection of representative robotics algorithms. It is both a reference implementation
and a runnable playground for planning, control, state estimation, reinforcement learning, robot dynamics, and robotics
environments.

The package targets Python `>=3.10`.

# 2. Build and test commands

- Install the project and its dependencies in editable mode: `pip install -e .`
- Install the test dependency with `pip install -e '.[test]'` and run the test suite with `pytest`.
- Run an algorithm example from the repository root, for example:
  `python examples/algorithms/planning/path_planning/run_a_star.py`
- Runnable examples demonstrate behavior; pytest tests belong in `tests/` and should check expected outcomes.
- The project uses Hatchling as its PEP 517 build backend. There is no standalone build command or project-specific
  build command configured in `pyproject.toml`.

# 3. Repository structure, guidelines, and naming conventions

- `robotics_algorithm/` is the importable package.
- `robotics_algorithm/env/` contains the shared `BaseEnv` abstraction and concrete environments.
- `robotics_algorithm/robot/` contains robot dynamics and kinematics models.
- `robotics_algorithm/planning/` contains path planning, motion planning, and MDP/POMDP planning algorithms.
- `robotics_algorithm/control/` contains classical, optimal, and navigation control algorithms.
- `robotics_algorithm/state_estimation/` contains state estimation algorithms such as localization and SLAM.
- `robotics_algorithm/learning/` contains learning algorithms such as reinforcement learning and behaviour cloning.
- `robotics_algorithm/utils/` contains shared math, MDP, tree, and model helpers.
- `examples/algorithms/` contains runnable scripts that demonstrate individual algorithms.
- `examples/applications/` is for runnable demonstrations of higher-level applications.
- `tests/` contains pytest tests that check expected behavior.
- `robotics_applications/` contains higher-level robotics applications built from algorithms and models.

Keep algorithms separate from problems: consume a `BaseEnv` or robot model rather than baking a specific world into an
algorithm. `BaseEnv` defines state, action, observation, transition, reward, observability, and Gymnasium-style stepping;
`DiscreteSpace` and `ContinuousSpace` define domains; `Robot` subclasses provide dynamics simulation and local
linearization. Validate required environment capabilities near construction, store the environment or model, and expose
a focused `run(...)` or controller-style method.

Follow the naming patterns used in the package: use `snake_case` for modules, functions, and variables; `CapWords` for
classes; and `UPPER_SNAKE_CASE` for constants.

# 4. General coding guidelines

- Keep implementations readable and educational; prefer clear reference code over highly optimized framework code.
- Avoid introducing heavyweight dependencies unless the algorithm
strongly justifies them and no suitable existing dependency or pattern is available.
- Use NumPy arrays for states, actions, observations, and trajectories unless an existing API requires otherwise.
- Preserve the boundary between algorithm logic, robot dynamics, and environment-specific details.
- Prefer structured environment methods such as `sample_state_transition`, `state_transition_func`, `reward_func`,
  `observation_func`, and `state_transition_jacobian` over duplicating environment mechanics.
- Check algorithm assumptions near construction, following nearby implementations such as A*, Dijkstra, LQR, and MPC.
- Add or update a runnable example when new algorithm behavior benefits from demonstration or manual validation.
- Match the Ruff-compatible style configured in `pyproject.toml`: 120-character lines, single quotes, and space
  indentation.

## Think before coding

- State assumptions explicitly. If uncertain, ask; do not silently choose among materially different interpretations.
- Prefer the simplest approach that fully solves the request. Avoid speculative features and abstractions for single-use
  code.

## Make surgical changes

- Touch only what the request requires. Do not refactor unrelated code or fix unrelated pre-existing issues.
- Match existing patterns and preserve intended behavior.
- Remove imports, variables, or functions made unused by your changes, but do not clean up unrelated dead code.
- Every changed line should trace directly to the request.
