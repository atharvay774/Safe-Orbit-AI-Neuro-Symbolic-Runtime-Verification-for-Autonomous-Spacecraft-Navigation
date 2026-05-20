#!/usr/bin/env python3
"""
Neuro-Symbolic Runtime Verification Framework
for Safe Autonomous Spacecraft Maneuvers

MAIN ENTRY POINT

This system integrates:
- PPO Reinforcement Learning spacecraft agent
- Symbolic runtime verifier with safety constraints
- Safe replanning with escape mode
- Runtime telemetry and explainability
- Advanced visualization and analytics

Architecture: Neural (RL) -> Symbolic (Verifier) -> Safe Execution
The symbolic verifier ALWAYS has final authority.
"""

from __future__ import annotations
import os
import sys
import time
import json
import traceback
import numpy as np
from typing import Dict, Any, Optional

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Core modules
from environment.spacecraft_env import SpacecraftEnv
from environment.physics_engine import PhysicsEngine
from agents.rl_agent import RLAgent
from agents.action_mapper import ActionMapper
from verifier.runtime_verifier import RuntimeVerifier
from planner.replanner import Replanner
from telemetry.telemetry_logger import TelemetryLogger
from telemetry.mission_logger import MissionLogger
from telemetry.event_tracker import EventType
from explainability.explanation_engine import ExplanationEngine
from visualization.trajectory_plotter import TrajectoryPlotter
from visualization.animation_renderer import AnimationRenderer
from visualization.safety_heatmap import SafetyHeatmap
from visualization.dashboard_renderer import DashboardRenderer
from analytics.metrics_engine import MetricsEngine
from analytics.mission_statistics import MissionStatistics
from analytics.performance_analyzer import PerformanceAnalyzer


def load_configs() -> Dict[str, Any]:
    """Load all configuration files."""
    configs = {}
    config_dir = os.path.join(PROJECT_ROOT, "configs")

    for name in ["simulation_config", "safety_config", "environment_config"]:
        path = os.path.join(config_dir, f"{name}.yaml")
        if os.path.exists(path):
            try:
                import yaml
                with open(path, "r") as f:
                    configs[name] = yaml.safe_load(f)
            except Exception as e:
                print(f"  [WARN] Failed to load {name}.yaml: {e}")
                configs[name] = {}
        else:
            configs[name] = {}

    return configs


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 70)
    print("  NEURO-SYMBOLIC RUNTIME VERIFICATION FRAMEWORK")
    print("  Safe Autonomous Spacecraft Navigation")
    print("=" * 70)
    print()
    print("  Architecture: RL Agent -> Symbolic Verifier -> Safe Execution")
    print("  The symbolic verifier ALWAYS has final authority.")
    print()
    print("=" * 70 + "\n")


def print_mission_summary(metrics, stats_summary, perf_analysis):
    """Print final mission summary."""
    print("\n" + "=" * 70)
    print("  MISSION COMPLETE")
    print("=" * 70)

    status = "SUCCESS - Target Reached" if metrics.mission_success else "INCOMPLETE"
    print(f"\n  Mission Status:     {status}")
    print(f"  Total Steps:        {metrics.total_steps}")
    print(f"  Total Reward:       {metrics.total_reward:.1f}")
    print(f"  Safety Score:       {metrics.safety_compliance_score:.1f}/100")
    print(f"  Path Efficiency:    {metrics.path_efficiency:.4f}")
    print(f"  Rejection Ratio:    {metrics.rejection_ratio:.2%}")
    print(f"  Interventions:      {metrics.total_interventions}")
    print(f"  Escape Activations: {metrics.escape_activations}")
    print(f"  Min Debris Dist:    {metrics.min_debris_distance_achieved:.2f}")
    print(f"  Avg Verifier Time:  {metrics.avg_verification_time_ms:.3f}ms")

    print("\n" + "-" * 40)
    print("  SAFETY ARCHITECTURE PERFORMANCE:")
    print("-" * 40)

    if "safety_architecture" in perf_analysis:
        sa = perf_analysis["safety_architecture"]
        print(f"  Verifier Effectiveness: {sa.get('verifier_effectiveness', 'N/A')}")
        print(f"  Intervention Rate:      {sa.get('intervention_rate', 0):.4f}")
        print(f"  Safety Compliance:      {sa.get('safety_compliance_score', 0):.1f}/100")

    if "real_time_capability" in perf_analysis:
        rtc = perf_analysis["real_time_capability"]
        print(f"\n  Real-Time Assessment:   {rtc.get('assessment', 'N/A')}")
        print(f"  Avg Step Time:          {rtc.get('avg_step_time_ms', 0):.2f}ms")

    print("\n" + "=" * 70)


def run_simulation(configs: Optional[Dict[str, Any]] = None, max_steps: Optional[int] = None) -> Dict[str, Any]:
    """
    Run the complete neuro-symbolic spacecraft simulation.

    Pipeline per step:
    1. RL Agent proposes action
    2. Runtime Verifier checks safety
    3. If unsafe -> Replanner finds alternative
    4. Safe action executed
    5. Telemetry logged
    6. Explanation generated
    7. Analytics accumulated

    Returns dict with all results and file paths.
    """
    if configs is None:
        configs = load_configs()

    sim_config = configs.get("simulation_config", {})
    safety_config = configs.get("safety_config", {})
    env_config = configs.get("environment_config", {})

    # Override max_steps if provided
    if max_steps is not None:
        sim_config.setdefault("simulation", {})["max_steps"] = max_steps

    print_banner()

    # === INITIALIZATION ==================================================
    print("  [INIT] Initializing Neuro-Symbolic Spacecraft System...")

    # Environment
    env = SpacecraftEnv(sim_config=sim_config, env_config=env_config)
    print("  [INIT] Spacecraft environment initialized.")

    # Physics engine (separate instance for verifier predictions)
    physics = PhysicsEngine(
        world_width=env.world_width,
        world_height=env.world_height,
        max_speed=env.max_speed,
        max_acceleration=env.max_acceleration,
        dt=env.dt,
        debris_boundary_behavior=env_config.get("debris", {}).get("boundary_behavior", "bounce")
    )
    print("  [INIT] Physics engine initialized.")

    # RL Agent
    model_path = os.path.join(
        PROJECT_ROOT,
        sim_config.get("rl_agent", {}).get("model_path", "models/spacecraft_ppo.zip")
    )
    agent = RLAgent(
        model_path=model_path,
        target_position=env.target_position,
        verbose=True
    )
    agent.initialize(env=env)
    print(f"  [INIT] RL Agent initialized (mode: {agent.mode_name}).")

    # Runtime Verifier
    sc_config = sim_config.get("spacecraft", {})
    verifier = RuntimeVerifier(
        safety_radius=sc_config.get("safety_radius", 1.5),
        max_speed=sc_config.get("max_speed", 2.0),
        max_acceleration=sc_config.get("max_acceleration", 1.5),
        boundary_margin=sc_config.get("boundary_margin", 0.5),
        world_bounds=np.array([env.world_width, env.world_height]),
        prediction_horizon=safety_config.get("verifier", {}).get("prediction_horizon", 5),
        physics_engine=physics,
        escape_rejection_limit=safety_config.get("verifier", {}).get("escape_mode", {}).get(
            "consecutive_rejections_limit", 5
        ),
        verbose=True
    )
    print("  [INIT] Runtime Verifier initialized.")

    # Replanner
    replanner = Replanner(
        runtime_verifier=verifier,
        target_position=env.target_position,
        world_bounds=np.array([env.world_width, env.world_height]),
        escape_duration=safety_config.get("verifier", {}).get("escape_mode", {}).get("escape_duration", 5),
        hover_priority=safety_config.get("replanner", {}).get("hover_priority", True)
    )
    print("  [INIT] Safe Replanner initialized.")

    # Telemetry
    telemetry = TelemetryLogger(
        output_dir=os.path.join(PROJECT_ROOT, "outputs/logs"),
        console_output=True
    )
    mission_logger = MissionLogger(
        output_dir=os.path.join(PROJECT_ROOT, "outputs/logs")
    )
    print("  [INIT] Telemetry system initialized.")

    # Explainability
    explanation_engine = ExplanationEngine(
        output_dir=os.path.join(PROJECT_ROOT, "outputs/explanations"),
        verbose=True
    )
    print("  [INIT] Explanation Engine initialized.")

    # Visualization
    trajectory_plotter = TrajectoryPlotter(
        world_size=(env.world_width, env.world_height),
        safety_radius=env.safety_radius,
        target_position=env.target_position,
        output_dir=os.path.join(PROJECT_ROOT, "outputs/plots")
    )

    animation_renderer = AnimationRenderer(
        world_size=(env.world_width, env.world_height),
        safety_radius=env.safety_radius,
        target_position=env.target_position,
        fps=sim_config.get("visualization", {}).get("animation_fps", 5),
        output_dir=os.path.join(PROJECT_ROOT, "outputs/animations")
    )

    safety_heatmap = SafetyHeatmap(
        world_size=(env.world_width, env.world_height),
        safety_radius=env.safety_radius,
        output_dir=os.path.join(PROJECT_ROOT, "outputs/plots")
    )

    dashboard_renderer = DashboardRenderer(
        world_size=(env.world_width, env.world_height),
        safety_radius=env.safety_radius,
        target_position=env.target_position,
        output_dir=os.path.join(PROJECT_ROOT, "outputs/plots")
    )
    print("  [INIT] Visualization Engine initialized.")

    # Analytics
    metrics_engine = MetricsEngine(output_dir=os.path.join(PROJECT_ROOT, "outputs/analytics"))
    mission_statistics = MissionStatistics()
    performance_analyzer = PerformanceAnalyzer()
    print("  [INIT] Analytics Engine initialized.")

    # === RESET ENVIRONMENT ===============================================
    print("\n  [MISSION] Resetting environment...")
    obs, info = env.reset(seed=sim_config.get("simulation", {}).get("seed", 42))

    # Log mission start
    mission_logger.log_mission_start({
        "world_size": [env.world_width, env.world_height],
        "start_position": env.start_position.tolist(),
        "target_position": env.target_position.tolist(),
        "debris_count": len(env.world_state.debris_list),
        "max_steps": sim_config.get("simulation", {}).get("max_steps", 200)
    })

    # Action space
    ActionMapper.print_action_space()

    print(f"\n  [MISSION] Spacecraft at ({env.start_position[0]:.1f}, {env.start_position[1]:.1f})")
    print(f"  [MISSION] Target at ({env.target_position[0]:.1f}, {env.target_position[1]:.1f})")
    print(f"  [MISSION] Debris objects: {len(env.world_state.debris_list)}")
    print(f"  [MISSION] Starting simulation...\n")

    # === SIMULATION LOOP =================================================
    step_count = 0
    total_reward = 0.0
    done = False

    # Data accumulators for visualization
    # NOTE: All lists include the initial state (index 0) so they are
    # aligned with spacecraft_positions which has N+1 entries for N steps.
    spacecraft_positions = [env.world_state.spacecraft.position.copy()]
    spacecraft_velocities = [env.world_state.spacecraft.velocity.copy()]
    debris_history = [env.world_state.get_debris_positions()]
    intervention_steps = []
    replan_steps = []
    escape_steps = []
    distance_to_target_list = [env.world_state.distance_to_target()]
    min_debris_distance_list = [env.world_state.min_distance_to_debris()]
    risk_scores = [0.0]  # No risk at initial state
    rewards_list = [0.0]  # No reward at initial state

    actual_max_steps = sim_config.get("simulation", {}).get("max_steps", 200)

    try:
        while not done and step_count < actual_max_steps:
            step_start_time = time.perf_counter()
            step_count += 1

            # Get current state for verifier
            state = env.get_state_for_verifier()
            current_pos = state["spacecraft_position"]
            current_vel = state["spacecraft_velocity"]
            debris_positions = state["debris_positions"]
            debris_velocities = state["debris_velocities"]
            position_history = [p.copy() for p in env.world_state.spacecraft_history[-20:]]

            # ── STEP 1: RL Agent Proposes Action ──────────────────────────
            proposed_action = agent.propose_action(obs, deterministic=True)

            # ── STEP 2: Runtime Verifier Checks Safety ────────────────────
            verify_start = time.perf_counter()
            verification_result = verifier.verify_action(
                action_id=proposed_action,
                spacecraft_position=current_pos,
                spacecraft_velocity=current_vel,
                debris_positions=debris_positions,
                debris_velocities=debris_velocities,
                position_history=position_history
            )
            verify_time_ms = (time.perf_counter() - verify_start) * 1000

            # Predict next state for logging
            predicted_pos, predicted_vel = physics.predict_state(
                current_pos, current_vel, proposed_action
            )

            # ── STEP 3: Handle Verifier Decision ──────────────────────────
            final_action = proposed_action
            replanned = False
            replanned_action = proposed_action

            if not verification_result.approved:
                # Action rejected -> replan
                replan_start = time.perf_counter()
                replan_result = replanner.replan(
                    rejected_action_id=proposed_action,
                    rejected_result=verification_result,
                    spacecraft_position=current_pos,
                    spacecraft_velocity=current_vel,
                    debris_positions=debris_positions,
                    debris_velocities=debris_velocities,
                    position_history=position_history
                )
                replan_time_ms = (time.perf_counter() - replan_start) * 1000
                performance_analyzer.record_replan_time(replan_time_ms)

                final_action = replan_result.replanned_action
                replanned = True
                replanned_action = replan_result.replanned_action

                intervention_steps.append(step_count - 1)
                replan_steps.append(step_count - 1)

                if replan_result.escape_activated:
                    escape_steps.append(step_count - 1)
                    mission_logger.log_escape_event(step_count, replan_result.replan_reason)

            # ── STEP 4: Execute Safe Action ───────────────────────────────
            obs, reward, terminated, truncated, info = env.step(final_action)
            total_reward += reward
            done = terminated or truncated

            # ── STEP 5: Record Step Time ──────────────────────────────────
            step_time_ms = (time.perf_counter() - step_start_time) * 1000
            performance_analyzer.record_step_time(step_time_ms)
            performance_analyzer.record_verification_time(verify_time_ms)

            # ── STEP 6: Update Data Accumulators ──────────────────────────
            spacecraft_positions.append(env.world_state.spacecraft.position.copy())
            spacecraft_velocities.append(env.world_state.spacecraft.velocity.copy())
            debris_history.append(env.world_state.get_debris_positions())

            dist_target = env.world_state.distance_to_target()
            min_debris = env.world_state.min_distance_to_debris()
            distance_to_target_list.append(dist_target)
            min_debris_distance_list.append(min_debris)
            risk_scores.append(verification_result.verdict.risk_score)
            rewards_list.append(reward)

            # ── STEP 7: Record Metrics ────────────────────────────────────
            metrics_engine.record_step(
                position=env.world_state.spacecraft.position,
                velocity=env.world_state.spacecraft.velocity,
                reward=reward,
                verifier_approved=verification_result.approved,
                intervention=not verification_result.approved,
                escape_mode=verification_result.escape_mode,
                replanned=replanned,
                replan_success=replanned and final_action != proposed_action,
                verification_time_ms=verify_time_ms,
                min_debris_distance=min_debris,
                target_reached=env.world_state.is_target_reached()
            )

            # ── STEP 8: Log Telemetry ─────────────────────────────────────
            mission_status = "ACTIVE"
            if env.world_state.is_target_reached():
                mission_status = "TARGET REACHED"
            elif done and not env.world_state.is_target_reached():
                mission_status = "MISSION END"
            elif verification_result.escape_mode:
                mission_status = "ESCAPE MODE"
            elif not verification_result.approved:
                mission_status = "INTERVENTION"

            telemetry.log_step(
                step=step_count,
                position=env.world_state.spacecraft.position,
                velocity=env.world_state.spacecraft.velocity,
                proposed_action=proposed_action,
                predicted_position=predicted_pos,
                predicted_velocity=predicted_vel,
                verifier_approved=verification_result.approved,
                verifier_reason=verification_result.reasoning,
                risk_score=verification_result.verdict.risk_score,
                replanned=replanned,
                replanned_action=replanned_action,
                reward=reward,
                mission_status=mission_status,
                escape_mode=verification_result.escape_mode,
                intervention=not verification_result.approved,
                min_debris_distance=min_debris,
                distance_to_target=dist_target
            )

            # ── STEP 9: Generate Explanation ───────────────────────────────
            violated_rules = [
                v.rule_name for v in verification_result.verdict.violations if v.violated
            ]
            explanation_engine.explain_step(
                step=step_count,
                position=env.world_state.spacecraft.position,
                velocity=env.world_state.spacecraft.velocity,
                proposed_action=proposed_action,
                predicted_position=predicted_pos,
                predicted_velocity=predicted_vel,
                verifier_approved=verification_result.approved,
                verifier_reason=verification_result.reasoning,
                risk_score=verification_result.verdict.risk_score,
                violated_rules=violated_rules,
                replanned=replanned,
                replanned_action=replanned_action,
                final_action=final_action,
                escape_mode=verification_result.escape_mode,
                verification_result=verification_result
            )

    except KeyboardInterrupt:
        print("\n\n  [MISSION] Simulation interrupted by user.")
    except Exception as e:
        print(f"\n\n  [ERROR] Simulation failed: {e}")
        traceback.print_exc()

    # === POST-SIMULATION =================================================
    print(f"\n{'=' * 70}")
    print("  SIMULATION COMPLETE - GENERATING OUTPUTS")
    print(f"{'=' * 70}\n")

    # Compute metrics
    metrics = metrics_engine.compute_metrics(
        target_position=env.target_position,
        start_position=env.start_position
    )

    # Log mission end
    mission_logger.log_mission_end(
        step=step_count,
        success=metrics.mission_success,
        total_reward=total_reward,
        position=env.world_state.spacecraft.position,
        target_reached=metrics.target_reached,
        stats=metrics.to_dict()
    )

    # === GENERATE VISUALIZATIONS =========================================
    file_paths = {}

    print("  [OUTPUT] Generating trajectory plot...")
    try:
        valid_intervention_pos = [
            spacecraft_positions[s] for s in intervention_steps if s < len(spacecraft_positions)
        ]
        traj_path = trajectory_plotter.plot_trajectory(
            spacecraft_positions=spacecraft_positions,
            debris_positions_list=debris_history,
            intervention_positions=valid_intervention_pos,
            filename="trajectory_plot.png"
        )
        file_paths["trajectory"] = traj_path
        print(f"    Saved: {traj_path}")
    except Exception as e:
        print(f"    Failed: {e}")
        file_paths["trajectory"] = ""

    print("  [OUTPUT] Generating trajectory with debris trails...")
    try:
        valid_intervention_pos = [
            spacecraft_positions[s] for s in intervention_steps if s < len(spacecraft_positions)
        ]
        traj_debris_path = trajectory_plotter.plot_trajectory_with_debris_trails(
            spacecraft_positions=spacecraft_positions,
            debris_history=debris_history,
            intervention_positions=valid_intervention_pos,
            filename="trajectory_with_debris.png"
        )
        file_paths["trajectory_debris"] = traj_debris_path
        print(f"    Saved: {traj_debris_path}")
    except Exception as e:
        print(f"    Failed: {e}")
        file_paths["trajectory_debris"] = ""

    print("  [OUTPUT] Generating safety heatmap...")
    try:
        heatmap_path = safety_heatmap.plot_heatmap(
            debris_positions=env.world_state.get_debris_positions(),
            spacecraft_position=env.world_state.spacecraft.position,
            target_position=env.target_position,
            filename="safety_heatmap.png"
        )
        file_paths["heatmap"] = heatmap_path
        print(f"    Saved: {heatmap_path}")
    except Exception as e:
        print(f"    Failed: {e}")
        file_paths["heatmap"] = ""

    print("  [OUTPUT] Generating mission dashboard...")
    try:
        dashboard_path = dashboard_renderer.render_dashboard(
            spacecraft_positions=spacecraft_positions,
            spacecraft_velocities=spacecraft_velocities,
            debris_final_positions=env.world_state.get_debris_positions(),
            intervention_steps=intervention_steps,
            distance_to_target=distance_to_target_list,
            min_debris_distance=min_debris_distance_list,
            risk_scores=risk_scores,
            rewards=rewards_list,
            filename="mission_dashboard.png"
        )
        file_paths["dashboard"] = dashboard_path
        print(f"    Saved: {dashboard_path}")
    except Exception as e:
        print(f"    Failed: {e}")
        file_paths["dashboard"] = ""

    print("  [OUTPUT] Generating mission animation...")
    try:
        anim_path = animation_renderer.render_animation(
            spacecraft_positions=spacecraft_positions,
            spacecraft_velocities=spacecraft_velocities,
            debris_history=debris_history,
            intervention_steps=intervention_steps,
            replan_steps=replan_steps,
            escape_steps=escape_steps,
            filename="mission_animation.gif"
        )
        file_paths["animation"] = anim_path
        print(f"    Saved: {anim_path}")
    except Exception as e:
        print(f"    Animation failed: {e}")
        file_paths["animation"] = ""

    # === SAVE LOGS AND REPORTS ===========================================
    print("  [OUTPUT] Saving telemetry logs...")
    try:
        log_path = telemetry.save_logs("mission_telemetry.json")
        text_log_path = telemetry.save_text_log("mission_log.txt")
        file_paths["telemetry"] = log_path
        file_paths["text_log"] = text_log_path
        print(f"    Saved: {log_path}")
        print(f"    Saved: {text_log_path}")
    except Exception as e:
        print(f"    Failed: {e}")

    print("  [OUTPUT] Saving mission log...")
    try:
        mission_log_path = mission_logger.save_mission_log("mission_data.json")
        file_paths["mission_log"] = mission_log_path
        print(f"    Saved: {mission_log_path}")
    except Exception as e:
        print(f"    Failed: {e}")

    print("  [OUTPUT] Generating explanation reports...")
    try:
        report_paths = explanation_engine.generate_all_reports()
        for name, path in report_paths.items():
            print(f"    {name}: {path}")
        file_paths["explanations"] = report_paths
    except Exception as e:
        print(f"    Failed: {e}")
        file_paths["explanations"] = {}

    # === SAVE ANALYTICS ==================================================
    print("  [OUTPUT] Saving analytics...")
    try:
        metrics_path = metrics_engine.save_metrics(metrics, "final_metrics.json")
        file_paths["metrics"] = metrics_path
        print(f"    Saved: {metrics_path}")
    except Exception as e:
        print(f"    Failed: {e}")

    # Statistics
    stats_summary = mission_statistics.compute_summary(metrics)
    stats_report = mission_statistics.format_summary_report(stats_summary)

    # Performance analysis
    perf_analysis = performance_analyzer.analyze(metrics)
    perf_report = performance_analyzer.format_analysis_report(perf_analysis)

    # Save combined reports
    reports_dir = os.path.join(PROJECT_ROOT, "outputs/analytics")
    os.makedirs(reports_dir, exist_ok=True)

    try:
        with open(os.path.join(reports_dir, "mission_statistics.txt"), "w") as f:
            f.write(stats_report)
        with open(os.path.join(reports_dir, "performance_analysis.txt"), "w") as f:
            f.write(perf_report)
        mission_report = mission_logger.generate_mission_report()
        with open(os.path.join(reports_dir, "mission_report.txt"), "w") as f:
            f.write(mission_report)
        print("    Saved: mission_statistics.txt, performance_analysis.txt, mission_report.txt")
    except Exception as e:
        print(f"    Report save failed: {e}")

    # === PRINT FINAL SUMMARY =============================================
    print_mission_summary(metrics, stats_summary, perf_analysis)

    print(f"\n  Generated Files:")
    for name, path in file_paths.items():
        if isinstance(path, dict):
            for sub_name, sub_path in path.items():
                print(f"    {name}/{sub_name}: {sub_path}")
        elif path:
            print(f"    {name}: {path}")
    print()

    return {
        "metrics": metrics,
        "stats_summary": stats_summary,
        "perf_analysis": perf_analysis,
        "file_paths": file_paths
    }


if __name__ == "__main__":
    try:
        configs = load_configs()
        results = run_simulation(configs)
    except Exception as e:
        print(f"\n  [FATAL] Unhandled error: {e}")
        traceback.print_exc()
        sys.exit(1)
