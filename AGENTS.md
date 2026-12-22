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
- `robotics_algorithm/core_algorithms/` contains core robotics algorithms.
- `robotics_algorithm/domain_algorithms/` contains domain-specific algorithms, using core algorithms as the fundations but with domain-specific tricks and adaptations. (E.g Extended Kalman Filter vs Fast-LIO2).
- `robotics_algorithm/env/` contains the shared `BaseEnv` abstraction and concrete environments.
- `robotics_algorithm/robot/` contains robot dynamics and kinematics models.
- `robotics_algorithm/core_algorithms/planning/` contains path planning, motion planning, and MDP/POMDP
  planning algorithms.
- `robotics_algorithm/core_algorithms/control/` contains classical, optimal, and navigation control algorithms.
- `robotics_algorithm/core_algorithms/state_estimation/` contains state estimation algorithms such as
  localization and SLAM.
- `robotics_algorithm/core_algorithms/learning/` contains learning algorithms such as reinforcement
  learning and behaviour cloning.
- `robotics_algorithm/utils/` contains shared math, MDP, tree, and model helpers.
- `examples/algorithms/` contains runnable scripts that demonstrate individual algorithms.
- `examples/applications/` is for runnable demonstrations of higher-level applications.
- `tests/` contains pytest tests that check expected behavior.
- `robotics_algorithm/domain_algorithms/navigation/` contains cost-aware path planning and Fast-LIO2.

Keep algorithms separate from problems: consume a `BaseEnv` or robot model rather than baking a specific world into an
algorithm. `BaseEnv` defines state, action, observation, transition, reward, observability, and Gymnasium-style stepping;
`DiscreteSpace` and `ContinuousSpace` define domains; `Robot` subclasses provide dynamics simulation and local
linearization. Validate required environment capabilities near construction, store the environment or model, and expose
a focused `run(...)` or controller-style method.

## Naming conventions
- Follow the package's naming patterns: use `snake_case` for modules, functions, and variables;
  `CapWords` for classes; and `UPPER_SNAKE_CASE` for constants.
- For frame-related values, use `<entity_frame>_<quantity>_<reference_frame>`, where the
  reference frame is the frame in which the value is expressed. For example, `base_pose_world`
  means the robot base pose expressed in the world frame.
- Name frame transformation matrices `T_<source_frame>_to_<target_frame>` and rotation matrices
  `R_<source_frame>_to_<target_frame>`.
- Use `state` or `s` for states, `action` or `a` for actions, and `observation` or `obs` for
  observations. Do not use `control` as a synonym for `action`.

## Comment style
- Use a `# ------- <> --------` heading only for a large, self-contained code block or major algorithm section. Do
  not use it for individual methods or small steps. For example:
  `# - Let's start implementing attention mechanism in transformer`
- Use concise `#` comments for smaller steps when they clarify the code.
- Explain key algorithm steps and equations where they help readers understand the implementation.
  For mathematical code, define the variables and coordinate frames, and explain how the equations
  produce the implemented terms or matrix entries. For example, for a range-and-bearing Jacobian,
  define `dx = landmark_x - x`, `dy = landmark_y - y`, and `r = sqrt(dx**2 + dy**2)`, then
  document the range derivatives `[-dx/r, -dy/r, 0]` and bearing derivatives
  `[dy/r**2, -dx/r**2, -1]`. Avoid comments that merely restate the code.
- Add concise end-of-line comments only when they provide useful context, such as
  `P_k = G @ self.state_cov @ G.transpose()  # Expressed in state_k's frame.`
- Give every function and class a Google-style docstring. Use sections such as `Args:`, `Returns:`,
  and `Raises:` where applicable. For example:

  ```python
  """Constructor.

  Args:
      env (BaseEnv): A planning environment.
      horizon (int): Number of control intervals in the trajectory.
      max_iter (int): Maximum number of optimizer iterations.
  """
  ```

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
- Match the Ruff-compatible style configured in `pyproject.toml`: 100-character lines, single quotes, and space
  indentation.
- Mark overridden methods with `@override` from `typing`.

## Think before coding

- State assumptions explicitly. If uncertain, ask; do not silently choose among materially different interpretations.
- Prefer the simplest approach that fully solves the request. Avoid speculative features and abstractions for single-use
  code.

## Make surgical changes

- Touch only what the request requires. Do not refactor unrelated code or fix unrelated pre-existing issues.
- Match existing patterns and preserve intended behavior.
- Remove imports, variables, or functions made unused by your changes, but do not clean up unrelated dead code.
- Every changed line should trace directly to the request.

# 5. Test files

- Avoid adding unnecessary tests, especially while behavior is still changing during implementation.
- Do not add tests under `tests/` unless the user specifically asks for them.
- Put quick, temporary validation scripts in `tmp/` and remove them when finished.
