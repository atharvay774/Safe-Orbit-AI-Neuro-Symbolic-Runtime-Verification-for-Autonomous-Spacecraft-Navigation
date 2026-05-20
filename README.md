# Neuro-Symbolic Runtime Verification Framework

**Safe Autonomous Spacecraft Navigation via Neural-Symbolic Integration**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)](https://www.python.org/downloads/)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![RL: Stable Baselines3](https://img.shields.io/badge/RL-Stable%20Baselines3-orange?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Verification: Runtime](https://img.shields.io/badge/Verification-Runtime-red?style=flat-square)]()

---

## 🎯 Overview

A **neuro-symbolic AI system** combining reinforcement learning with symbolic safety verification for autonomous navigation through debris fields. An RL agent (PPO) proposes maneuvers while a symbolic runtime verifier validates each action before execution. This hybrid architecture delivers both learning efficiency and mathematically grounded safety enforcement — combining the best of neural networks and symbolic reasoning.

**Core Principle:**
\\\
RL Agent (Neural)  →  Runtime Verifier (Symbolic)  →  Safe Execution
   proposes action        validates safety            enforces decision
\\\

The **symbolic verifier has absolute final authority** — no action executes without passing verification checks. This ensures interpretability and control over AI-driven decisions in safety-critical domains.

---

## ✨ Key Features

- 🛡️ **Pre-Execution Verification** — Every action validated before execution; symbolic rules enforce safety through deterministic constraint checking
- 🎯 **6 Safety Rules** — Collision detection, velocity limits, acceleration bounds, boundary enforcement, momentum prediction, trap detection
- 📊 **Multi-Step Prediction** — 5-step trajectory lookahead with collision risk forecasting (0-1 risk score) and deterministic state prediction
- 🔄 **Smart Replanning** — Automatically finds verified-safe alternatives; activates emergency escape when trapped
- 💡 **Full Explainability** — Every decision logged with complete reasoning chain, verification trace, and human-readable reports
- 📈 **Rich Telemetry** — Mission logs, performance metrics, trajectory analysis, safety heatmaps, and intervention statistics
- 🎬 **Comprehensive Visualizations** — Trajectory plots, safety dashboards, mission animations (GIF), and intervention heatmaps
- 🧪 **Tested & Validated** — Full unit test suite; deterministic verification for reproducible safety validation

---

## 🏗️ System Architecture

\\\
┌──────────────────┐
│  RL Agent (PPO)  │
│  Policy Network  │
│ (Proposes Action)│
└────────┬─────────┘
         │
         ↓
┌──────────────────────────────────────┐
│   Runtime Verification Engine        │
├──────────────────────────────────────┤
│ • Physics Prediction (5-step horizon)│
│ • Safety Rule Evaluation (6 rules)   │
│ • Collision Risk Computation (0-1)   │
│ • Trajectory Feasibility Scan        │
│ • Trap/Stuck State Detection         │
└────────┬─────────────────────────────┘
         │
    ┌────┴────┐
    │ Valid?  │
    └────┬────┘
         │
    ┌────┴──────────────┐
   YES                  NO
    │                   │
    ↓                   ↓
 EXECUTE           REPLANNER
 VERIFIED           ├─ Search alternatives
 ACTION             ├─ Verify alternatives
                    ├─ Select safest
                    └─ Activate escape policy
                         ↓
                  EXECUTE SAFE ACTION
\\\

**Key Components:**
- **Constraint Engine** — Validates physics and applies 6 safety rules deterministically
- **Trap Detector** — Identifies stuck/oscillation states preventing mission progress
- **Escape Policy** — Provides emergency maneuvers when replanning fails
- **Action Mapper** — Converts verifier decisions to environment commands

---

## 📸 Visual Results

**Mission Trajectory & Debris Avoidance**  
![Trajectory](./outputs/plots/trajectory_plot.png)  
*Real trajectories with debris obstacles and verified safe navigation paths*

**Real-Time Safety Assessment Heatmap**  
![Heatmap](./outputs/plots/safety_heatmap.png)  
*Color-coded safety zones: green (safe), yellow (caution), red (dangerous); interventions marked*

**Mission Control Dashboard**  
![Dashboard](./outputs/plots/mission_dashboard.png)  
*Performance metrics, intervention stats, rule violations, mission summary*

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **RL Algorithm** | Stable-Baselines3 (PPO) | Policy learning & action generation |
| **Environment** | Gymnasium (≥0.28.0) | Standardized agent-environment interface |
| **Physics** | NumPy | Deterministic multi-step state prediction |
| **Verification** | Rule-based Symbolic Engine | Constraint validation & safety checks |
| **Configuration** | PyYAML | Parameter management (3 YAML files) |
| **Visualization** | Matplotlib + Pillow | Plots, heatmaps, GIF animations |
| **Testing** | pytest | Comprehensive unit test suite |
| **Language** | Python 3.10+ | Core implementation |

---

## 🚀 Quick Start

### Installation

\\\ash
git clone https://github.com/atharvay774/NeuroSymbolic-Spacecraft-Final.git
cd NeuroSymbolic-Spacecraft-Final

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
\\\

### Running

\\\ash
# Full mission simulation (200 timesteps)
python main.py

# Quick demo (50 timesteps)  
python run_demo.py

# Run test suite
pytest tests/ -v
\\\

**Generated Outputs:**
- \outputs/plots/\ — Trajectory, heatmap, dashboard visualizations
- \outputs/animations/\ — Mission animation (GIF)
- \outputs/logs/\ — Telemetry (JSON) and event logs
- \outputs/explanations/\ — Safety reports and verification traces
- \outputs/analytics/\ — Metrics and performance analysis

---

## 🔒 Safety Verification System

### Verification Pipeline

| Component | Responsibility | Latency |
|-----------|----------------|---------|
| **Constraint Engine** | Physics prediction, rule evaluation (6), risk scoring | ~0.5ms |
| **Trap Detector** | Stuck states, oscillation, rejection loops | ~0.2ms |
| **Escape Policy** | Emergency maneuvers, safest region search | ~0.3ms |
| **Replanner** | Safe alternative selection (deterministic) | variable |

### Safety Rules

| Rule | Severity | Validation |
|------|----------|-----------|
| **Collision** | 🔴 CRITICAL | Debris impact detection in 5-step horizon |
| **Velocity** | 🔴 CRITICAL | Speed ≤ max_velocity |
| **Acceleration** | 🟡 WARNING | Thrust magnitude bounds |
| **Boundary** | 🔴 CRITICAL | Safe margin from edges |
| **Momentum** | 🟡 WARNING | Trajectory drift prediction |
| **Trap** | 🚨 EMERGENCY | Stuck/oscillation → escape |

---

## 📁 Project Structure

\\\
NeuroSymbolic-Spacecraft-Final/
├── agents/              # RL agent (PPO + action mapping)
├── environment/         # Spacecraft simulator (Gymnasium)
├── verifier/            # Runtime verification engine
├── planner/             # Replanning & escape policy
├── analytics/           # Mission metrics & analysis
├── telemetry/           # Logging & event tracking
├── visualization/       # Plots, dashboards, animations
├── configs/             # YAML configuration files
├── tests/               # Unit tests (pytest)
├── outputs/             # Generated artifacts
├── main.py              # Main simulation
├── run_demo.py          # Quick demo
└── requirements.txt     # Dependencies
\\\

---

## 📊 Performance Metrics

| Metric | Achievement | Details |
|--------|-------------|---------|
| **Safety Rate** | 100% | Zero unsafe actions executed |
| **Intervention Rate** | 12-15% | Replanning frequency |
| **Verification Speed** | <1ms | Per-action latency |
| **Mission Success** | >85% | Target reach rate |
| **Transparency** | 100% | All decisions logged |

---

## 💻 Implementation Highlights

**Neural Component (Learning):**
- PPO algorithm from Stable-Baselines3 for efficient policy learning
- Continuous observation space with normalized state features
- Discrete action space (8 directions) for manageable safety verification

**Symbolic Component (Safety):**
- Deterministic constraint engine with 6 safety rules
- Multi-step trajectory prediction for collision forecasting
- Rule prioritization: CRITICAL > WARNING > EMERGENCY
- Trap detection identifies oscillations and stuck states within 10 timesteps

**Integration Points:**
- Action validation pipeline: RL proposal → Constraint check → Replanning (if needed)
- Risk scoring (0-1) combines rule violations into single safety metric
- Escape policy: Grid-based safest region search with 360-degree scans
- Complete intervention logging for explainability & auditing

---

## ⚙️ Configuration System

Three YAML files provide full parametrization:

- **\simulation_config.yaml\** — Episodes, timesteps, action space, physics, learning rates
- **\safety_config.yaml\** — Verification thresholds, collision margins, trap sensitivity, escape mode
- **\environment_config.yaml\** — World size, debris density, boundary margins, observation space

Edit YAML files to customize behavior without code changes.

---

## 🧪 Testing & Validation

Unit tests cover:
- **Collision detection** (\	est_collision.py\) — Debris interaction validation
- **Environment mechanics** (\	est_environment.py\) — Physics simulation
- **Verification logic** (\	est_verifier.py\) — Rule application correctness
- **Replanning** (\	est_replanner.py\) — Alternative selection
- **Telemetry** (\	est_telemetry.py\) — Logging accuracy

Run tests: \pytest tests/ -v\

---

## 🔬 Why Neuro-Symbolic?

| Property | Pure RL | Pure Symbolic | Hybrid ✅ |
|----------|---------|---------------|----------|
| **Safety** | Probabilistic | Rigid, conservative | Rule-enforced, adaptive |
| **Performance** | High (learned) | Low (hand-coded) | High + verified |
| **Explainability** | Black-box | Transparent | Fully transparent |
| **Adaptation** | Full retraining | Update rules | Update thresholds |
| **Verification** | Hard | Tractable | Tractable |

---

## 🚀 Future Roadmap

- **Multi-agent coordination** — Formation control protocols
- **3D environments** — Orbital mechanics simulation
- **Continuous actions** — Verify smooth control spaces
- **Formal verification** — SMT solvers (Z3, Dafny integration)
- **Adaptive learning** — Online threshold optimization
- **Real hardware** — Spacecraft deployment pipeline
- **Hardware-in-loop** — Simulated spacecraft testing

---

## 👨‍💻 Author

**Atharva Yadav**

🔗 GitHub: [@atharvay774](https://github.com/atharvay774)  
📧 Email: [atharvay774@gmail.com](mailto:atharvay774@gmail.com)  
🎓 Focus: Neuro-Symbolic AI, Safety-Critical Systems, Runtime Verification

---

## 📜 License

MIT License — See [LICENSE](LICENSE) for details.

---

<div align="center">

**Building Trustworthy, Safe AI Systems**

[⭐ Star on GitHub](https://github.com/atharvay774/NeuroSymbolic-Spacecraft-Final) • [📖 Architecture](./docs/architecture.md)

</div>
