# Workflow Document

## Neuro-Symbolic Runtime Verification Framework — Simulation Workflow

This document describes the step-by-step simulation loop, the interaction between the RL agent and the verifier, the replanning process, and the output generation pipeline.

---

## 1. Step-by-Step Simulation Loop

### 1.1 Pre-Simulation: Initialization

Before the simulation loop begins, the system initializes all components:

```
1. Load YAML configurations
   └── simulation_config.yaml → simulation parameters
   └── environment_config.yaml → world, physics, debris
   └── safety_config.yaml → verifier, rules, escape

2. Create Environment
   └── SpacecraftEnv(sim_config, env_config)
       └── PhysicsEngine(world_width, world_height, max_speed, ...)
       └── DebrisGenerator(world_width, world_height, speed_range, ...)
       └── WorldState(start_position, start_velocity, target_position)

3. Create standalone PhysicsEngine for verifier predictions
   └── PhysicsEngine(...) [separate instance, no side effects on environment]

4. Create RL Agent
   └── RLAgent(model_path, target_position)
       └── PolicyLoader(model_path)
           └── If model file exists: load PPO model
           └── If model file missing: enable heuristic mode

5. Create Runtime Verifier
   └── RuntimeVerifier(safety_radius, max_speed, max_acceleration, ...)
       └── ConstraintEngine(...)
           └── CollisionChecker(safety_radius, prediction_horizon)
           └── SafetyRules(safety_radius, max_speed, max_acceleration, ...)
       └── TrapDetector(rejection_threshold)

6. Create Replanner
   └── Replanner(runtime_verifier, target_position, ...)
       └── SafeActionSelector(constraint_engine, target_position)
       └── EscapePolicy(runtime_verifier, world_bounds, escape_duration)

7. Create Observability Components
   └── TelemetryLogger(output_dir, console_output)
   └── MissionLogger(output_dir)
   └── ExplanationEngine(output_dir)
       └── VerifierReasoning()
       └── RuntimeTraceGenerator(output_dir)

8. Create Visualization Components
   └── TrajectoryPlotter(world_size, safety_radius, target_position, output_dir)
   └── AnimationRenderer(world_size, safety_radius, target_position, fps, output_dir)
   └── SafetyHeatmap(world_size, safety_radius, output_dir)
   └── DashboardRenderer(world_size, safety_radius, target_position, output_dir)

9. Create Analytics Components
   └── MetricsEngine(output_dir)
   └── MissionStatistics()
   └── PerformanceAnalyzer()
```

### 1.2 Environment Reset

```
obs, info = env.reset(seed=42)

1. Set random seed for reproducibility
2. Initialize WorldState with start_position and start_velocity
3. Generate debris objects from configuration
4. Record initial spacecraft position in history
5. Compute initial observation vector (32-dimensional):
   - [pos_x, pos_y, vel_x, vel_y, rel_target_x, rel_target_y, target_dist,
      debris_1_rel_x, debris_1_rel_y, debris_1_vel_x, debris_1_vel_y, debris_1_dist,
      debris_2_..., debris_3_..., debris_4_..., debris_5_...]
6. Log mission start event
7. Print action space mapping
8. Initialize data accumulators:
   - spacecraft_positions = [initial_position]
   - spacecraft_velocities = [initial_velocity]
   - debris_history = [initial_debris_positions]
   - intervention_steps = []
   - replan_steps = []
   - escape_steps = []
   - distance_to_target_list = [initial_distance]
   - min_debris_distance_list = [initial_min_debris_dist]
   - risk_scores = [0.0]
   - rewards_list = [0.0]
```

### 1.3 Main Simulation Loop

The loop repeats until the environment signals `done` or `step_count >= max_steps`:

```
while not done and step_count < max_steps:

    ── STEP 1: RL AGENT PROPOSES ACTION ──────────────────────────

    proposed_action = agent.propose_action(obs, deterministic=True)

    If PPO model loaded:
        action = PPO.predict(obs, deterministic=True)
    Else (heuristic mode):
        Compute direction to target
        Compute debris avoidance vector
        Combine: direction * 1.0 + debris_avoidance * 0.5
        Map to nearest discrete action (0-8)
        10% chance of random action to avoid stuck states


    ── STEP 2: RUNTIME VERIFIER CHECKS SAFETY ────────────────────

    state = env.get_state_for_verifier()
    verification_result = verifier.verify_action(
        action_id=proposed_action,
        spacecraft_position=state["spacecraft_position"],
        spacecraft_velocity=state["spacecraft_velocity"],
        debris_positions=state["debris_positions"],
        debris_velocities=state["debris_velocities"],
        position_history=env.world_state.spacecraft_history[-20:]
    )

    Inside verify_action():
        a. ConstraintEngine.evaluate_action()
           → Predict next state (position + velocity)
           → Evaluate 6 safety rules
           → Compute risk score
           → Multi-step predictive verification (if debris velocities available)
           → Return ConstraintVerdict

        b. TrapDetector.update(position, was_rejected)
           → Track position history
           → Track consecutive rejections

        c. TrapDetector.detect()
           → Check rejection loop
           → Check oscillation
           → Check stuck condition
           → Return TrapDetection

        d. Render verdict:
           → If any CRITICAL/EMERGENCY violation: approved = False
           → If trap detected: escape_mode = True
           → Build human-readable reasoning string


    ── STEP 3: HANDLE VERIFIER DECISION ──────────────────────────

    final_action = proposed_action
    replanned = False

    if not verification_result.approved:
        replan_result = replanner.replan(
            rejected_action_id=proposed_action,
            rejected_result=verification_result,
            spacecraft_position, spacecraft_velocity,
            debris_positions, debris_velocities,
            position_history
        )

        final_action = replan_result.replanned_action
        replanned = True

        Record intervention step
        Record replan step

        if replan_result.escape_activated:
            Record escape step
            Log escape event


    ── STEP 4: EXECUTE SAFE ACTION ───────────────────────────────

    obs, reward, terminated, truncated, info = env.step(final_action)
    total_reward += reward
    done = terminated or truncated

    Inside env.step():
        a. Apply action via physics engine
        b. Update spacecraft position and velocity
        c. Move all debris objects
        d. Record debris snapshot
        e. Compute reward:
           - Timestep penalty (-1.0)
           - Target proximity bonus (+5.0 if closer)
           - Moving away penalty (-2.0 if farther)
           - Target reached bonus (+100.0)
           - Debris proximity penalty (-5.0 if closer)
           - Safety margin bonus (+2.0 if all debris beyond safety radius)
        f. Check termination:
           - Target reached → terminated
           - Collision (min debris dist < 0.3) → terminated + collision penalty
           - Out of bounds → terminated + OOB penalty
           - Max steps → truncated


    ── STEP 5: RECORD STEP TIME ──────────────────────────────────

    step_time_ms = (time.perf_counter() - step_start_time) * 1000
    performance_analyzer.record_step_time(step_time_ms)
    performance_analyzer.record_verification_time(verify_time_ms)


    ── STEP 6: UPDATE DATA ACCUMULATORS ──────────────────────────

    spacecraft_positions.append(current_position)
    spacecraft_velocities.append(current_velocity)
    debris_history.append(current_debris_positions)
    distance_to_target_list.append(current_distance)
    min_debris_distance_list.append(min_debris_dist)
    risk_scores.append(verification_result.verdict.risk_score)
    rewards_list.append(reward)


    ── STEP 7: RECORD METRICS ────────────────────────────────────

    metrics_engine.record_step(
        position, velocity, reward,
        verifier_approved, intervention, escape_mode,
        replanned, replan_success, verification_time_ms,
        min_debris_distance, target_reached
    )


    ── STEP 8: LOG TELEMETRY ─────────────────────────────────────

    Determine mission_status:
        "TARGET REACHED" if target reached
        "MISSION END" if done without reaching target
        "ESCAPE MODE" if escape mode active
        "INTERVENTION" if action rejected
        "ACTIVE" otherwise

    telemetry.log_step(
        step, position, velocity,
        proposed_action, predicted_position, predicted_velocity,
        verifier_approved, verifier_reason, risk_score,
        replanned, replanned_action,
        reward, mission_status, escape_mode, intervention,
        min_debris_distance, distance_to_target
    )


    ── STEP 9: GENERATE EXPLANATION ──────────────────────────────

    violated_rules = [v.rule_name for v in verification_result.verdict.violations if v.violated]

    explanation_engine.explain_step(
        step, position, velocity,
        proposed_action, predicted_position, predicted_velocity,
        verifier_approved, verifier_reason, risk_score,
        violated_rules, replanned, replanned_action, final_action,
        escape_mode, verification_result
    )

    Inside explain_step():
        a. VerifierReasoning.generate_reasoning()
           → Build causal chain explaining the decision
           → Store reasoning entry in history
        b. RuntimeTraceGenerator.generate_trace()
           → Generate step-level trace entry
        c. Track interventions (if action rejected)
        d. Track safety events (if escape mode or rules violated)
```

### 1.4 Post-Simulation

After the loop exits (mission complete, interrupted, or error):

```
1. Compute Final Metrics
   metrics = metrics_engine.compute_metrics(target_position, start_position)

2. Log Mission End
   mission_logger.log_mission_end(step, success, total_reward, position, ...)

3. Generate Visualizations (in order):
   a. Trajectory Plot (trajectory_plot.png)
      → Spacecraft path, debris positions, intervention markers
   b. Trajectory with Debris Trails (trajectory_with_debris.png)
      → Spacecraft path overlaid with debris motion trails
   c. Safety Heatmap (safety_heatmap.png)
      → 2D risk heatmap around debris objects
   d. Mission Dashboard (mission_dashboard.png)
      → 6-panel: trajectory, velocity, distances, risk, reward
   e. Mission Animation (mission_animation.gif)
      → Frame-by-frame playback with spacecraft, debris, markers

4. Save Logs:
   a. mission_telemetry.json → Structured JSON telemetry
   b. mission_log.txt → Human-readable text log
   c. mission_data.json → Mission lifecycle data

5. Generate Explanation Reports:
   a. mission_report.txt → Executive summary + detailed reasoning log
   b. verifier_trace.txt → Step-by-step verifier trace
   c. safety_summary.txt → Intervention and safety event summary
   d. intervention_report.txt → Detailed intervention analysis
   e. runtime_trace.json → Machine-readable verification trace

6. Save Analytics:
   a. final_metrics.json → Complete mission metrics
   b. mission_statistics.txt → Statistical summary
   c. performance_analysis.txt → Real-time capability assessment
   d. mission_report.txt → Combined analytics report

7. Print Mission Summary to Console
   → Mission status, steps, reward, safety score
   → Path efficiency, rejection ratio, interventions
   → Escape activations, minimum debris distance
   → Average verification time
   → Real-time assessment
```

---

## 2. How the RL Agent and Verifier Interact

### 2.1 Interaction Pattern: Propose-Verify-Execute

The RL agent and runtime verifier follow a strict **propose-verify-execute** pattern:

```
RL Agent           Runtime Verifier           Environment
   │                      │                       │
   │ propose_action(obs)  │                       │
   │─────────────────────>│                       │
   │                      │                       │
   │                      │ verify_action(...)     │
   │                      │──┐                     │
   │                      │  │ Predict state       │
   │                      │  │ Check rules         │
   │                      │  │ Detect traps        │
   │                      │  │ Render verdict      │
   │                      │<─┘                     │
   │                      │                       │
   │   approved=True/False│                       │
   │<─────────────────────│                       │
   │                      │                       │
   │ If approved:         │                       │
   │──────────────────────│──────────────────────>│
   │  env.step(action)    │                       │
   │                      │                       │
   │ If rejected:         │                       │
   │ Replanner intervenes │                       │
   │──────────────────────│──────────────────────>│
   │  env.step(safe_alt)  │                       │
```

### 2.2 Authority Model

The authority model is **unidirectional and absolute**:

- The RL agent **can only propose** actions — it has no execution authority
- The runtime verifier **has absolute veto power** — it can reject any action
- The replanner **can only select from verified-safe alternatives** — it cannot bypass the verifier
- Even the escape policy's actions are verified before execution

This ensures that **no unsafe action can ever reach the environment**, regardless of what the RL agent proposes.

### 2.3 Interaction Scenarios

**Scenario A: Normal Operation (Action Approved)**

```
Step N:
  RL Agent proposes: action=4 (right)
  Verifier predicts: position moves right, no debris nearby
  Verifier evaluates: all 6 rules PASS
  Verifier verdict: APPROVED (risk_score=0.0)
  Action executed: env.step(4)
```

**Scenario B: Intervention (Action Rejected, Replanned)**

```
Step N:
  RL Agent proposes: action=5 (up_right)
  Verifier predicts: position moves toward debris at (5.0, 5.0)
  Verifier evaluates: collision_check FAILS (distance=1.2 < safety_radius=1.5)
  Verifier verdict: REJECTED (risk_score=0.53)
  Replanner invoked:
    1. Try hover (action=0): SAFE → select hover
  Final action: env.step(0) [hover instead of up_right]
```

**Scenario C: Escape Mode (Trapped, Emergency Override)**

```
Step N-4: action rejected, replan to hover
Step N-3: action rejected, replan to hover
Step N-2: action rejected, replan to left
Step N-1: action rejected, replan to hover
Step N:   action rejected (5th consecutive rejection)
  TrapDetector: rejection_loop detected
  Escape mode ACTIVATED
  EscapePolicy: find safest region → (2.0, 8.0)
  EscapePolicy: select action toward (2.0, 8.0) → action=6 (up_left)
  Verify escape action: SAFE
  Final action: env.step(6)
  ... escape continues for 5 steps ...
  Escape mode DEACTIVATES
  RL Agent resumes control
```

---

## 3. Replanning Process

### 3.1 Replanning Trigger

Replanning is triggered when `verification_result.approved == False`. The replanner receives:
- The rejected action ID
- The verification result (including violated rules, risk score, trap detection)
- The current spacecraft state and debris state

### 3.2 Three-Stage Fallback

The replanner follows a strict three-stage fallback hierarchy:

**Stage 1: Hover (Priority Fallback)**

If `hover_priority` is enabled (default: true), the replanner first checks whether hovering (action 0) is safe:

```python
hover_verdict = constraint_engine.evaluate_action(action_id=0, ...)
if hover_verdict.safe:
    return ReplanResult(replanned_action=0, escape_activated=False,
                       reason="Emergency hover activated as safe fallback maneuver.")
```

Hover is the preferred fallback because:
- It adds no kinetic energy (no new velocity)
- It cannot cause collision if the current position is safe
- It allows the debris field to evolve, potentially opening new paths

**Stage 2: Goal-Directed Safe Action Selection**

If hover is not safe, the `SafeActionSelector` searches for a safe action that also makes progress toward the target:

```python
# Get all safe actions from the constraint engine
safe_actions = constraint_engine.find_safe_actions(position, velocity, debris, ...)

# Score each safe action by combined safety + progress
for action_id, verdict in safe_actions:
    progress_score = compute_progress_score(verdict.predicted_position, target)
    combined_score = 0.7 * (1.0 - verdict.risk_score) + 0.3 * progress_score

# Select the highest-scoring safe action
best_action = max(scored_actions, key=lambda x: x.combined_score)
```

The weights (0.7 safety, 0.3 progress) prioritize safety while still making goal-directed progress.

**Stage 3: Escape Policy**

If no safe action exists (all 9 actions are rejected), the escape policy activates:

```python
escape_policy.activate()
escape_action = escape_policy.compute_escape_action(position, velocity, debris, ...)
# Even the escape action is verified
escape_verdict = constraint_engine.evaluate_action(escape_action, ...)
```

### 3.3 Replanning Statistics

The replanner tracks:
- `total_replans`: Number of replanning events
- `successful_replans`: Number of replans that found a safe alternative (stages 1-2)
- `escape_activations`: Number of times stage 3 was required
- `replan_success_rate`: successful_replans / total_replans

---

## 4. Output Generation Pipeline

### 4.1 Visualization Pipeline

After the simulation loop completes, five visualization outputs are generated in sequence:

**1. Trajectory Plot (`trajectory_plot.png`)**
- 2D plot of spacecraft trajectory as a line
- Debris positions shown as scatter points
- Intervention positions marked with red X markers
- Target position marked with a star
- Start position marked with a circle
- Safety radius circles around debris

**2. Trajectory with Debris Trails (`trajectory_with_debris.png`)**
- Same as trajectory plot, but adds debris motion trails
- Each debris object's path shown as a faded line
- Shows how the debris field evolved during the mission

**3. Safety Heatmap (`safety_heatmap.png`)**
- 2D heatmap overlay on the world
- Colors represent risk level based on distance to debris
- Green = safe (far from debris), Red = dangerous (near debris)
- Current spacecraft position and target shown as markers

**4. Mission Dashboard (`mission_dashboard.png`)**
- Six-panel subplot layout:
  - Top-left: Spacecraft trajectory
  - Top-right: Velocity magnitude over time
  - Middle-left: Distance to target over time
  - Middle-right: Minimum debris distance over time
  - Bottom-left: Risk score over time
  - Bottom-right: Cumulative reward over time

**5. Mission Animation (`mission_animation.gif`)**
- Frame-by-frame animation at configurable FPS (default: 5)
- Each frame shows: spacecraft position, debris positions, trajectory trail
- Color-coded markers: red for intervention steps, orange for replan steps, magenta for escape steps
- Progress bar at the bottom

### 4.2 Log Pipeline

**Telemetry JSON (`mission_telemetry.json`)**
```json
[
  {
    "step": 1,
    "position": [1.414, 1.414],
    "velocity": [0.414, 0.414],
    "proposed_action": 5,
    "predicted_position": [2.242, 2.242],
    "predicted_velocity": [0.828, 0.828],
    "verifier_approved": true,
    "verifier_reason": "Action 'up_right' APPROVED. All safety constraints satisfied.",
    "risk_score": 0.0,
    "replanned": false,
    "replanned_action": 5,
    "reward": 2.0,
    "mission_status": "ACTIVE",
    "escape_mode": false,
    "intervention": false,
    "min_debris_distance": 3.45,
    "distance_to_target": 9.89
  },
  ...
]
```

**Mission Data JSON (`mission_data.json`)**
```json
{
  "mission_start": {
    "world_size": [10.0, 10.0],
    "start_position": [1.0, 1.0],
    "target_position": [9.0, 9.0],
    "debris_count": 5,
    "max_steps": 200
  },
  "mission_end": {
    "step": 147,
    "success": true,
    "total_reward": 423.5,
    "target_reached": true,
    "metrics": { ... }
  }
}
```

### 4.3 Explanation Pipeline

Four explanation reports are generated:

**1. Mission Report (`mission_report.txt`)**
- Executive summary: total steps, interventions, safety events
- Rules violated by frequency
- Detailed reasoning log: every rejected action with explanation and causal chain
- Safety preservation analysis

**2. Verifier Trace (`verifier_trace.txt`)**
- Step-by-step text trace of every verifier decision
- Includes: step number, action, verdict, risk score, violated rules

**3. Safety Summary (`safety_summary.txt`)**
- Total interventions and safety events
- Intervention log: step, rejected action, replacement, risk score
- Safety events: step, event type, description

**4. Intervention Report (`intervention_report.txt`)**
- Rejections by action type (which actions were most often rejected)
- Replacements by action type (which actions were most often used as replacements)
- Average and maximum intervention risk scores

**5. Runtime Trace JSON (`runtime_trace.json`)**
- Machine-readable version of the verifier trace
- Contains all step-level verification data in structured format

### 4.4 Analytics Pipeline

Three analytics outputs are generated:

**1. Final Metrics (`final_metrics.json`)**
- Complete metrics object with all computed values:
  - total_steps, total_reward, mission_success
  - safety_compliance_score, path_efficiency
  - rejection_ratio, total_interventions, escape_activations
  - min_debris_distance_achieved, avg_verification_time_ms

**2. Mission Statistics (`mission_statistics.txt`)**
- Aggregate statistical summary formatted as a readable report

**3. Performance Analysis (`performance_analysis.txt`)**
- Safety architecture effectiveness assessment
- Real-time capability assessment (average step time, verification time)
- Performance rating and recommendations

---

## 5. Error Handling and Robustness

### 5.1 Simulation-Level Error Handling

The main simulation loop is wrapped in a try/except block that catches:
- `KeyboardInterrupt`: Allows graceful manual termination
- `Exception`: Catches and reports any unexpected error with full traceback

### 5.2 Component-Level Error Handling

- **RL Agent:** If the PPO model prediction fails, falls back to the heuristic policy
- **Policy Loader:** If the model file is missing or incompatible, enables heuristic mode
- **Visualization:** Each visualization is wrapped in a try/except; failures are logged but don't stop the pipeline
- **Replanner:** If all safe actions fail, falls back to escape mode
- **Escape Policy:** If no safe directional action exists, defaults to hover

### 5.3 Graceful Degradation Hierarchy

```
PPO model available → Use PPO policy
   ↓ (model not available or prediction failed)
Heuristic policy → Use target-seeking + debris-avoidance heuristic
   ↓ (no safe actions found by replanner)
Hover → Stop and wait (safest passive action)
   ↓ (even hover is unsafe — extremely rare)
Escape mode → Navigate toward safest region
```

This hierarchy ensures the system **always** has a fallback, even in the most constrained situations.
