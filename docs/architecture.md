# Architecture Document

## Neuro-Symbolic Runtime Verification Framework — System Architecture

This document provides a detailed description of the system architecture, module responsibilities, data flow, the verification pipeline, the safety rule system, and the escape mode mechanism.

---

## 1. Module Responsibilities

### 1.1 Environment Module (`environment/`)

The environment module provides the Gymnasium-compatible simulation world in which the spacecraft operates.

| File | Class | Responsibility |
|------|-------|---------------|
| `spacecraft_env.py` | `SpacecraftEnv` | Gymnasium environment implementing `reset()` and `step()`. Manages episode lifecycle, reward computation, and termination conditions. Provides `get_state_for_verifier()` to export the full state dict needed by the verifier. |
| `world_state.py` | `WorldState` | Maintains the complete world state: spacecraft position/velocity, debris list, target position, and position history. Computes observations, distances, and target-reached checks. |
| `physics_engine.py` | `PhysicsEngine` | All physics computations: action application (thrust → velocity → position), velocity clamping, debris motion with boundary behavior (bounce/wrap), state prediction (used by the verifier for lookahead), and multi-step trajectory prediction. Defines the 9-action discrete action space. |
| `debris_generator.py` | `DebrisGenerator` | Generates debris objects from the environment configuration. Supports both predefined positions/velocities and random generation with configurable speed ranges and boundary behavior. |

**Key Design Decisions:**
- The environment's `step()` method applies actions directly — it does **not** perform safety checks. Safety verification is the sole responsibility of the verifier module, called from the main loop **before** `step()`.
- The physics engine is instantiated twice: once inside the environment (for environment dynamics) and once as a standalone instance (for the verifier's predictions). This prevents the verifier from side-effecting the environment state.

### 1.2 Agent Module (`agents/`)

The agent module contains the RL policy that proposes navigation actions.

| File | Class | Responsibility |
|------|-------|---------------|
| `rl_agent.py` | `RLAgent` | PPO-based agent that proposes actions from environment observations. Falls back to a heuristic policy when no trained model is available. The heuristic combines target-seeking and debris-avoidance vectors to produce reasonable actions. |
| `policy_loader.py` | `PolicyLoader` | Handles loading of the PPO model from a `.zip` file. Gracefully degrades when the model file is missing or incompatible, setting a flag that triggers heuristic mode. |
| `action_mapper.py` | `ActionMapper` | Maps between action IDs (0–8) and human-readable names. Provides action vectors for the heuristic policy and visualization modules. |

**Critical Constraint:** The RL agent only **proposes** actions. It has no authority to execute them directly. Every proposal must pass through the verifier.

### 1.3 Verifier Module (`verifier/`)

The verifier module is the symbolic component of the neuro-symbolic architecture. It has **final authority** over all actions.

| File | Class | Responsibility |
|------|-------|---------------|
| `runtime_verifier.py` | `RuntimeVerifier` | Central verification orchestrator. The main entry point is `verify_action()`, which coordinates constraint evaluation, trap detection, and verdict rendering. Tracks consecutive rejections and activates escape mode when thresholds are exceeded. |
| `constraint_engine.py` | `ConstraintEngine` | Unified constraint evaluation engine. Predicts the next state using the physics engine, evaluates all safety rules, computes risk scores, and performs multi-step predictive verification. Produces a `ConstraintVerdict` with a complete safety assessment. |
| `safety_rules.py` | `SafetyRules` | Six discrete, inspectable, explainable symbolic safety rules. Each rule evaluates a predicted state and returns a `RuleViolation` with severity, message, and details. Rules are: collision, velocity, acceleration, boundary, momentum, and trap. |
| `collision_checker.py` | `CollisionChecker` | Collision detection and proximity analysis. Supports current-state and predicted-state collision checking, multi-step trajectory collision prediction, risk score computation (0.0–1.0 with inverse distance weighting), and per-debris risk mapping. |
| `trap_detector.py` | `TrapDetector` | Detects four trap conditions: oscillation (bouncing between few positions with high direction-change count), stuck (position spread below tolerance), rejection loop (consecutive verifier rejections ≥ threshold), and corner trap. Produces a `TrapDetection` result with confidence scoring. |

### 1.4 Planner Module (`planner/`)

The planner module handles replanning when the verifier rejects an action.

| File | Class | Responsibility |
|------|-------|---------------|
| `replanner.py` | `Replanner` | Replanning orchestrator. When the verifier rejects an action, the replanner follows a three-stage fallback: (1) try hover, (2) use `SafeActionSelector` for goal-directed replanning, (3) activate `EscapePolicy` if no safe alternative exists. |
| `safe_action_selector.py` | `SafeActionSelector` | Selects the safest action that also makes progress toward the target. Queries the constraint engine for all safe actions, then ranks them by a combined score: `0.7 × safety + 0.3 × progress`. Returns the highest-scoring safe action. |
| `escape_policy.py` | `EscapePolicy` | Emergency escape policy for trapped spacecraft. Activates when the trap detector identifies a trap condition. Computes the safest region in the world (farthest from all debris and boundaries via grid search), selects the action most aligned with the direction to safety, and verifies the escape action before returning it. Escape mode runs for a configurable duration and then automatically deactivates. |

### 1.5 Telemetry Module (`telemetry/`)

The telemetry module records all runtime data for analysis and replay.

| File | Class | Responsibility |
|------|-------|---------------|
| `telemetry_logger.py` | `TelemetryLogger` | Step-level telemetry logging. Records position, velocity, proposed action, predicted state, verifier decision, risk score, replan status, reward, and mission status per step. Outputs both JSON and text formats. |
| `mission_logger.py` | `MissionLogger` | Mission lifecycle logging. Records mission start, mission end, and escape events. Generates a combined mission report. |
| `event_tracker.py` | `EventType` / Event tracking | Defines event types (intervention, escape, violation, etc.) and tracks their occurrence counts and timestamps. |

### 1.6 Explainability Module (`explainability/`)

The explainability module generates human-readable explanations for every verifier decision.

| File | Class | Responsibility |
|------|-------|---------------|
| `explanation_engine.py` | `ExplanationEngine` | Central explainability orchestrator. Generates four reports: mission report, verifier trace, safety summary, and intervention report. Tracks interventions and safety events internally. |
| `verifier_reasoning.py` | `VerifierReasoning` | Generates reasoning entries with causal chains explaining why actions were rejected. Tracks rejection statistics by rule type. |
| `runtime_trace_generator.py` | `RuntimeTraceGenerator` | Generates step-by-step traces in both text and JSON formats. Each trace entry includes the full decision context: proposed action, predicted state, verifier result, violated rules, and replan information. |

### 1.7 Visualization Module (`visualization/`)

| File | Class | Responsibility |
|------|-------|---------------|
| `trajectory_plotter.py` | `TrajectoryPlotter` | Plots spacecraft trajectory with optional debris positions and intervention markers. Supports debris trail visualization showing debris paths over time. |
| `safety_heatmap.py` | `SafetyHeatmap` | Generates a 2D risk heatmap showing safety zones around debris objects. |
| `animation_renderer.py` | `AnimationRenderer` | Renders a frame-by-frame animation of the mission, saved as a GIF. Shows spacecraft position, debris motion, intervention markers, and escape mode indicators. |
| `dashboard_renderer.py` | `DashboardRenderer` | Renders a multi-panel dashboard with six sub-plots: trajectory, velocity, distance to target, minimum debris distance, risk scores over time, and cumulative reward. |

### 1.8 Analytics Module (`analytics/`)

| File | Class | Responsibility |
|------|-------|---------------|
| `metrics_engine.py` | `MetricsEngine` | Computes comprehensive mission metrics: total steps, total reward, mission success, safety compliance score, path efficiency, rejection ratio, intervention count, escape activations, minimum debris distance achieved, average verification time, and more. |
| `mission_statistics.py` | `MissionStatistics` | Statistical summary computation and formatting. Produces aggregate statistics over the mission's duration. |
| `performance_analyzer.py` | `PerformanceAnalyzer` | Real-time performance analysis. Tracks step times, verification times, and replan times. Assesses real-time capability and safety architecture effectiveness. |

---

## 2. Data Flow Between Modules

### 2.1 Initialization Flow

```
main.py
  │
  ├── load_configs() → configs dict
  │     ├── configs/simulation_config.yaml
  │     ├── configs/safety_config.yaml
  │     └── configs/environment_config.yaml
  │
  ├── SpacecraftEnv(sim_config, env_config)
  │     ├── PhysicsEngine(...)
  │     ├── DebrisGenerator(...)
  │     └── WorldState(...)
  │
  ├── PhysicsEngine(...)  [standalone instance for verifier]
  │
  ├── RLAgent(model_path, target_position)
  │     └── PolicyLoader(model_path)
  │
  ├── RuntimeVerifier(safety_radius, max_speed, ...)
  │     ├── ConstraintEngine(...)
  │     │     ├── CollisionChecker(...)
  │     │     └── SafetyRules(...)
  │     └── TrapDetector(...)
  │
  ├── Replanner(verifier, target_position, ...)
  │     ├── SafeActionSelector(constraint_engine, target_position)
  │     └── EscapePolicy(verifier, world_bounds)
  │
  ├── TelemetryLogger(output_dir)
  ├── MissionLogger(output_dir)
  ├── ExplanationEngine(output_dir)
  │     ├── VerifierReasoning()
  │     └── RuntimeTraceGenerator(output_dir)
  │
  ├── TrajectoryPlotter(world_size, ...)
  ├── AnimationRenderer(world_size, ...)
  ├── SafetyHeatmap(world_size, ...)
  ├── DashboardRenderer(world_size, ...)
  │
  ├── MetricsEngine(output_dir)
  ├── MissionStatistics()
  └── PerformanceAnalyzer()
```

### 2.2 Per-Step Data Flow

```
                    ┌─────────────────────────────────┐
                    │         Environment State         │
                    │  obs = env.get_observation()      │
                    │  state = env.get_state_for_verifier()
                    └───────────────┬─────────────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────────┐
                    │    RL Agent Proposes Action       │
                    │  proposed_action = agent.propose_action(obs)
                    └───────────────┬─────────────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────────┐
                    │    Runtime Verifier Checks        │
                    │  result = verifier.verify_action( │
                    │    action_id, position, velocity, │
                    │    debris_positions, debris_vels, │
                    │    position_history)               │
                    └───────┬─────────────┬───────────┘
                            │             │
                       APPROVED       REJECTED
                            │             │
                            │             ▼
                            │   ┌─────────────────────┐
                            │   │  Replanner.replan()   │
                            │   │  1. Try hover         │
                            │   │  2. SafeActionSelector│
                            │   │  3. EscapePolicy      │
                            │   └──────────┬──────────┘
                            │              │
                            │              ▼
                            │   replanned_action
                            │              │
                            ▼              ▼
                    ┌─────────────────────────────────┐
                    │    Execute Safe Action            │
                    │  obs, reward, done, trunc, info   │
                    │    = env.step(final_action)       │
                    └───────────────┬─────────────────┘
                                    │
                          ┌─────────┼─────────┐
                          ▼         ▼         ▼
                  ┌───────────┐ ┌───────┐ ┌───────────┐
                  │ Telemetry │ │Explain│ │ Analytics  │
                  │  Logger   │ │Engine │ │  Engine    │
                  └───────────┘ └───────┘ └───────────┘
```

### 2.3 Data Formats

**Verifier Input** (`get_state_for_verifier()`):
```python
{
    "spacecraft_position": np.ndarray,    # [x, y]
    "spacecraft_velocity": np.ndarray,    # [vx, vy]
    "debris_positions": List[np.ndarray], # [[x1,y1], [x2,y2], ...]
    "debris_velocities": List[np.ndarray],
    "target_position": np.ndarray,
    "world_bounds": np.ndarray,
    "safety_radius": float,
    "max_speed": float,
    "max_acceleration": float,
    "boundary_margin": float,
    "current_step": int
}
```

**VerificationResult**:
```python
{
    "action_id": int,
    "action_name": str,
    "approved": bool,
    "intervention": bool,
    "emergency_mode": bool,
    "escape_mode": bool,
    "verification_time_ms": float,
    "reasoning": str,
    "verdict": ConstraintVerdict,    # Contains violations, risk_score, predicted state
    "trap_detection": TrapDetection  # Contains trap_type, confidence, details
}
```

**ReplanResult**:
```python
{
    "original_action": int,
    "original_action_name": str,
    "replanned_action": int,
    "replanned_action_name": str,
    "escape_activated": bool,
    "replan_reason": str,
    "verdict": ConstraintVerdict
}
```

---

## 3. The Verification Pipeline

The verification pipeline is the most critical data path in the system. It processes every proposed action through multiple layers of safety analysis.

### 3.1 Pipeline Stages

**Stage 1: State Prediction**

The physics engine predicts the next state assuming the proposed action is taken:
```
predicted_position = current_position + (current_velocity + thrust * dt) * dt
predicted_velocity = current_velocity + thrust * dt
```
Velocity is clamped to `max_speed`. This prediction is deterministic and side-effect-free.

**Stage 2: Safety Rule Evaluation**

The `ConstraintEngine` evaluates all six safety rules against the predicted state:

1. **Collision Check** (CRITICAL): Computes Euclidean distance from the predicted position to each debris object. If the minimum distance is less than `safety_radius` (default 1.5 units), the rule is violated.

2. **Velocity Check** (CRITICAL): Computes the magnitude of the predicted velocity. If it exceeds `max_speed` (default 2.0 units/step), the rule is violated.

3. **Acceleration Check** (WARNING): Computes the velocity change magnitude (Δv). If it exceeds `max_acceleration` (default 1.5 units/step²), the rule is violated.

4. **Boundary Check** (CRITICAL): Checks if the predicted position is within world bounds with a margin (default 0.5 units from each edge). If outside, the rule is violated.

5. **Momentum Check** (WARNING): Checks if the spacecraft is close to a boundary AND moving toward it. This is a predictive check that catches situations where the spacecraft has momentum that will carry it out of bounds in subsequent steps even if the current action doesn't immediately violate the boundary.

6. **Trap Check** (EMERGENCY): Checks for trap conditions: consecutive rejections ≥ threshold (5) or oscillation detected (≤3 unique positions in last 10 steps). If triggered, the rule is violated with EMERGENCY severity.

**Stage 3: Risk Score Computation**

The `CollisionChecker.compute_risk_score()` produces a continuous risk score between 0.0 and 1.0:
- 1.0 if the predicted position is within collision radius of any debris
- Linear interpolation from 1.0 (at collision) to 0.0 (at safety radius)
- 0.0 if all debris are beyond the safety radius
- The maximum risk across all debris objects is used

**Stage 4: Multi-Step Predictive Verification**

If debris velocities are available and `prediction_horizon > 1`, the constraint engine performs a multi-step lookahead:
1. Predicts the spacecraft trajectory assuming no further thrust (coasting)
2. Predicts debris positions at each future step
3. Checks for future collisions along the predicted trajectory
4. If a collision is predicted within the horizon, adds a `predictive_collision` violation (WARNING severity)

This stage catches situations where an action is immediately safe but leads to an inescapable collision within a few steps.

**Stage 5: Trap Detection**

The `TrapDetector` maintains a sliding window of positions and a consecutive rejection counter. It checks for:
- **Rejection loop:** Consecutive rejections ≥ threshold → `trap_type = "rejection_loop"`
- **Oscillation:** ≤3 unique positions in the last 10 steps with ≥4 direction changes → `trap_type = "oscillation"`
- **Stuck:** Position standard deviation in the last 5 steps below tolerance → `trap_type = "stuck"`

**Stage 6: Verdict Rendering**

The `RuntimeVerifier` combines the constraint verdict and trap detection into a final `VerificationResult`:
- If any CRITICAL or EMERGENCY violation exists: `approved = False`
- If trap detected: `escape_mode = True`, `emergency_mode = True` (if rejection loop)
- The verifier tracks consecutive rejections and resets the counter on approval

### 3.2 Timing Guarantees

Verification is designed to be real-time compatible. Each verification call involves:
- 1 physics prediction (O(1))
- 6 safety rule evaluations (O(D) where D = number of debris)
- 1 risk score computation (O(D))
- 1 predictive verification loop (O(H × D) where H = prediction_horizon)
- 1 trap detection check (O(W) where W = history window)

With typical parameters (D=5, H=5, W=10), the total verification time is sub-millisecond on modern hardware.

---

## 4. Safety Rule System

### 4.1 Rule Architecture

Each safety rule is implemented as a discrete method in the `SafetyRules` class. The rule registry maps rule names to evaluation functions:

```python
self._rules = {
    "collision_check":    self._check_collision,
    "velocity_check":     self._check_velocity,
    "acceleration_check": self._check_acceleration,
    "boundary_check":     self._check_boundary,
    "momentum_check":     self._check_momentum,
    "trap_check":         self._check_trap,
}
```

### 4.2 Rule Evaluation

Rules are evaluated via `evaluate_all()`, which passes a shared context dict to each rule:

```python
context = {
    "predicted_position": ...,
    "predicted_velocity": ...,
    "current_velocity": ...,
    "action_id": ...,
    "debris_positions": ...,
    "position_history": ...,
    "rejection_count": ...
}
```

Each rule returns a `RuleViolation` with:
- `rule_name`: Identifier
- `violated`: Boolean
- `severity`: INFO | WARNING | CRITICAL | EMERGENCY
- `message`: Human-readable explanation
- `details`: Dict with quantitative data

### 4.3 Severity Hierarchy

| Severity | Meaning | Effect |
|----------|---------|--------|
| INFO | Rule evaluated, no violation | No effect on verdict |
| WARNING | Suboptimal or risky condition | Action rejected if any CRITICAL also present |
| CRITICAL | Immediate safety violation | Action unconditionally rejected |
| EMERGENCY | System in trap state | Escape mode activated |

The overall verdict is determined by `has_critical_violation()`: if any rule is violated with CRITICAL or EMERGENCY severity, the action is rejected.

### 4.4 Rule Configuration

All rules can be individually enabled/disabled via `safety_config.yaml`:

```yaml
safety_rules:
  collision_check:
    enabled: true
  velocity_check:
    enabled: true
  acceleration_check:
    enabled: true
  boundary_check:
    enabled: true
  momentum_check:
    enabled: true
  trap_check:
    enabled: true
```

### 4.5 Fast Path Evaluation

The `evaluate_critical()` method evaluates only the three critical rules (collision, velocity, boundary) for scenarios where fast rejection is needed. This is the "fast path" that catches the most dangerous violations with minimal computation.

---

## 5. Escape Mode Mechanism

The escape mode is the system's last line of defense when the RL policy cannot find a safe path forward.

### 5.1 Activation Conditions

Escape mode activates when the `TrapDetector` identifies one of these conditions:

| Condition | Detection Method | Threshold |
|-----------|-----------------|-----------|
| Rejection loop | Consecutive verifier rejections | ≥ 5 rejections |
| Oscillation | Unique positions in sliding window | ≤ 3 unique in 10 steps |
| Stuck | Position standard deviation | < 0.5 in 5 steps |

### 5.2 Escape Policy Algorithm

When escape mode is activated, the `EscapePolicy` takes over from the RL agent:

1. **Find Safest Region:**
   - Grid-search the world at 1.0-unit intervals
   - For each candidate position, compute:
     - Minimum distance to any debris
     - Minimum distance to any boundary
   - Select the position with the maximum combined distance (maximin criterion)

2. **Select Escape Direction:**
   - Compute the direction vector from current position to the safest region
   - Evaluate each non-hover action's alignment with this direction
   - For each candidate action, verify it is safe using the runtime verifier
   - Select the safe action with the highest alignment to the escape direction

3. **Verify Escape Action:**
   - Even the escape action is verified through the full constraint engine
   - If no directional action is safe, fall back to hover
   - If hover is also unsafe, the system is in a critical state (all 9 actions rejected)

4. **Execute and Monitor:**
   - Escape mode runs for a configurable duration (default: 5 steps)
   - After the escape duration expires, control returns to the RL agent
   - If the trap condition persists, escape mode can re-activate

### 5.3 Escape Mode State Machine

```
              ┌─────────────┐
              │   NORMAL     │
              │  RL Agent    │
              │  Controls    │
              └──────┬───────┘
                     │
          Trap detected (rejection loop,
          oscillation, or stuck condition)
                     │
                     ▼
              ┌─────────────┐
              │   ESCAPE     │
              │  MODE ON     │
              │  EscapePolicy│
              │  Controls    │
              └──────┬───────┘
                     │
          Escape duration expires OR
          spacecraft reaches safest region
                     │
                     ▼
              ┌─────────────┐
              │   NORMAL     │
              │  RL Agent    │
              │  Resumes     │
              └──────────────┘
```

### 5.4 Safety Guarantees During Escape

- Every escape action is verified through the same constraint engine as normal actions
- The escape policy never bypasses the verifier — it simply uses a different action-selection strategy
- If even the escape policy cannot find a safe action, the system defaults to hover (action 0), which minimizes kinetic energy
- Escape mode is duration-limited to prevent indefinite override of the RL agent

### 5.5 Deactivation

Escape mode deactivates automatically when:
- The escape duration counter reaches zero (default: 5 steps)
- The spacecraft reaches the target escape region (distance < 0.5 units)

After deactivation, the RL agent resumes control. If the trap condition still exists, the trap detector will re-detect it and re-activate escape mode on the next step.

---

## 6. Configuration Architecture

All system parameters are externalized into three YAML configuration files:

```
configs/
├── simulation_config.yaml    → SpacecraftEnv, RLAgent, reward shaping, visualization flags
├── environment_config.yaml   → PhysicsEngine, DebrisGenerator, action mapping, world dimensions
└── safety_config.yaml        → RuntimeVerifier, ConstraintEngine, SafetyRules, TrapDetector,
                                 EscapePolicy, Replanner, ExplanationEngine
```

Configuration loading follows a hierarchical override pattern:
1. Default values are defined in each class's `__init__` method
2. YAML configs override defaults
3. Command-line arguments (if any) override YAML configs

This design allows rapid experimentation by modifying YAML files without touching Python code.
