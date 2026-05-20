# Research Notes

## Neuro-Symbolic Runtime Verification Framework — Research Context

This document describes the research significance of the neuro-symbolic runtime verification framework, situates it within the broader research landscape, and outlines future research directions.

---

## 1. Neuro-Symbolic AI Significance

### 1.1 The Integration Challenge

The field of artificial intelligence has long been divided between two paradigms:

- **Symbolic AI** (GOFAI — Good Old-Fashioned AI) uses explicit rules, logic, and structured representations to reason about the world. It excels at tasks requiring precision, explainability, and formal guarantees, but struggles with the complexity and ambiguity of real-world perception and control.

- **Subsymbolular AI** (connectionist/deep learning) uses neural networks to learn patterns from data. It excels at perception, pattern recognition, and handling high-dimensional inputs, but operates as a black box with limited explainability and no formal safety guarantees.

**Neuro-symbolic AI** seeks to combine the strengths of both paradigms: the learning and generalization capabilities of neural networks with the reasoning, explainability, and verifiability of symbolic systems.

### 1.2 Integration Patterns in Neuro-Symbolic AI

The literature identifies several integration patterns for neuro-symbolic systems (Garcez et al., 2019; Raaijmakers, 2022):

| Pattern | Description | Example |
|---------|-------------|---------|
| **Neuro; Symbolic** | Neural and symbolic components operate independently | Neural perception → Symbolic planning |
| **Neuro → Symbolic** | Neural output feeds into symbolic reasoning | Image classification → Rule-based diagnosis |
| **Symbolic → Neuro** | Symbolic constraints guide neural learning | Logic constraints → Regularized training |
| **Neuro ↔ Symbolic** | Bidirectional interaction | Neural proposes, symbolic verifies, symbolic feedback improves neural |
| **Neuro ⊕ Symbolic** | Tight integration at architecture level | Differentiable logic programming |

This framework implements a **Neuro → Symbolic → Execution** pattern with a critical addition: **the symbolic component has veto authority**. This is distinct from advisory or corrective patterns where the symbolic component merely suggests — here, the symbolic verifier has **absolute enforcement power** over the neural policy's outputs.

### 1.3 Decision-Time Verification as a Novel Pattern

Most neuro-symbolic integration occurs at training time (e.g., logic constraints as regularization) or at planning time (e.g., neural perception feeding symbolic task planning). This framework demonstrates **decision-time verification**: the symbolic component evaluates each individual action at the moment it is proposed, immediately before execution.

Decision-time verification has several advantages:
- **No retraining required:** Safety constraints can be added or modified without retraining the neural policy
- **Adaptive to runtime conditions:** The verifier evaluates the actual state, not a training-time approximation
- **Composable:** Multiple independent safety rules can be combined without interfering with the neural policy
- **Auditable:** Every decision is logged with a complete reasoning chain

### 1.4 The Veto Authority Principle

A key design principle in this framework is that the symbolic verifier **always has final authority**. This is inspired by the concept of **runtime enforcement** from the formal methods literature (Falcone et al., 2011), where a monitor can not only observe but also modify or suppress system actions.

The veto authority principle ensures:
- No unsafe action can reach the environment, regardless of what the RL agent proposes
- The RL agent can be trained purely for performance, with safety handled externally
- The safety architecture is independent of the RL policy's quality or training state

This principle has implications for certification: if the symbolic verifier is proven correct (via formal methods), then the entire system inherits its safety guarantees, regardless of the neural component's behavior.

---

## 2. Runtime Verification Research Context

### 2.1 Runtime Verification vs. Formal Verification

**Formal verification** (model checking, theorem proving) proves properties about a system's design before deployment. It provides strong guarantees but requires:
- A complete formal model of the system
- Finite (and tractable) state spaces
- Significant expert effort

**Runtime verification** (RV) monitors a system's execution against a formal specification during operation. It provides weaker guarantees (monitoring, not proving) but:
- Works with any system, including black-box neural components
- Scales to complex, high-dimensional state spaces
- Can be deployed incrementally alongside existing systems

### 2.2 From Passive Monitoring to Active Enforcement

Traditional runtime verification is **passive**: the monitor observes the system and reports violations. This is insufficient for safety-critical systems where a violation means a collision or loss of control.

This framework implements **active runtime enforcement** (also called runtime shielding), where the monitor can:
- **Reject** unsafe actions before they are executed
- **Substitute** safe alternatives for rejected actions
- **Override** the neural policy entirely when trap conditions are detected

The concept of runtime shields was introduced in the context of reactive synthesis (Könighofer et al., 2017; Alshiekh et al., 2018), where a shield corrects the outputs of a reactive system to satisfy a temporal logic specification. This framework adapts the shielding concept to the RL setting with discrete action spaces.

### 2.3 Predictive Runtime Verification

A distinguishing feature of this framework is **multi-step predictive verification**: the verifier not only checks the immediate next state but also predicts the trajectory several steps ahead. This is motivated by the observation that some actions are safe in the immediate next step but lead to inescapable collisions within a few steps.

Predictive verification in this framework:
- Predicts spacecraft trajectory assuming no further thrust (coasting)
- Predicts debris positions using linear motion models with boundary behavior
- Checks for future collisions within the prediction horizon (default: 5 steps)
- Issues WARNING-level violations for predicted future collisions

This is related to **predictive runtime verification** (Zhang et al., 2012; Bartocci et al., 2018), which uses system models to predict future violations and take preventive action.

### 2.4 Trap Detection and Recovery

The trap detection mechanism addresses a problem specific to the neuro-symbolic setting: when the neural policy repeatedly proposes actions that the symbolic verifier rejects, the system can become stuck in a loop where:
1. The RL agent proposes an unsafe action
2. The verifier rejects it
3. The replanner substitutes a safe but suboptimal action (often hover)
4. The RL agent's observation doesn't change enough to propose a different action
5. The cycle repeats

This is analogous to the **shielding deadlock** problem identified in the safe RL literature (Jansen et al., 2020), where a shield can prevent all actions from a state, leaving the system unable to proceed.

The escape mode mechanism solves this by:
1. Detecting the trap condition (consecutive rejections, oscillation, or stuck state)
2. Temporarily overriding the RL policy with an escape strategy
3. Navigating toward the safest region in the world
4. Automatically returning control to the RL agent after the escape duration

This is a form of **graceful degradation** that ensures the system never enters a permanent deadlock.

---

## 3. Safety-Critical AI Systems

### 3.1 The Assurance Challenge

As AI systems are deployed in safety-critical domains — autonomous vehicles, medical devices, aerospace, nuclear control — the question of **assurance** becomes paramount. Traditional software assurance relies on testing and formal verification of deterministic code. Neural components, however, are inherently probabilistic and can fail in unpredictable ways on novel inputs.

This creates an **assurance gap**: how can we certify that an AI system will behave safely when we cannot enumerate all possible failure modes?

### 3.2 The Neuro-Symbolic Assurance Approach

This framework demonstrates a practical approach to closing the assurance gap:

```
Assurance Level    Traditional    Neuro-Symbolic (Ours)
───────────────    ───────────    ────────────────────
Neural component   Unassured      Unassured (but constrained)
Symbolic component N/A            Testable, verifiable, auditable
System-level       Unassured      Assured via symbolic guarantees
```

The key insight is that **we don't need to assure the neural component** — we only need to assure the symbolic verifier. If the verifier is correct, then the system is safe regardless of what the neural component does. This is a form of **argued safety** (as in the Goal Structuring Notation used in safety cases):

- Goal: No unsafe action is executed
- Strategy: All actions pass through the symbolic verifier
- Justification: The verifier evaluates all safety constraints; the verifier's code is simple and testable; the verifier has absolute veto authority
- Assumption: The verifier's safety rules are complete for the domain

### 3.3 Safety Standards and Certification

The framework's design aligns with several principles from safety standards:

**DO-178C (Airborne Systems):**
- Deterministic behavior: The verifier is fully deterministic
- Traceability: Every safety decision has a traceable rule and reasoning chain
- Verification independence: The verifier is independent of the RL agent

**ISO 26262 (Automotive):**
- Freedom from interference: The RL agent cannot bypass the verifier
- Graceful degradation: The escape mode provides a safe fallback

**NASA Procedural Requirements (NPR 7150.2):**
- Software safety: The verifier acts as an independent safety layer
- Testability: Each safety rule can be tested independently

### 3.4 The Orthogonal Safety Layer

The verifier functions as an **orthogonal safety layer** — a safety mechanism that is independent of the system it protects. This is a well-established pattern in safety engineering:

- **Watchdog timers** in embedded systems: independent hardware that resets a stuck processor
- **Interlocking systems** in manufacturing: independent mechanisms that prevent dangerous machine states
- **Circuit breakers** in power systems: independent devices that interrupt dangerous current flows

Similarly, the runtime verifier is an independent mechanism that prevents dangerous actions from reaching the environment. Its correctness does not depend on the RL agent's behavior.

---

## 4. Future Research Directions

### 4.1 Formal Verification of the Verifier

The current verifier uses hand-coded safety rules that are tested but not formally verified. Future work should:

- **Formalize safety rules** in a temporal logic (LTL or STL) to enable automated verification
- **Use SMT solvers** (e.g., Z3) to prove that the verifier is complete: every unsafe action is rejected, and every safe action is accepted
- **Generate safety certificates** that can be included in safety cases for regulatory review
- **Verify the verifier's implementation** against its specification using program verification tools (e.g., Dafny, Frama-C)

### 4.2 Adaptive Safety Constraints

The current safety rules use fixed thresholds (safety radius, max speed, etc.). Future work should explore:

- **Context-dependent safety constraints** that adapt based on the mission phase (e.g., tighter constraints during final approach, relaxed constraints during transit)
- **Probabilistic safety bounds** that account for uncertainty in debris trajectory prediction and sensor noise
- **Online threshold adaptation** that maintains formal safety envelopes while allowing the verifier to become less conservative as it gains confidence in the RL agent's safety awareness
- **Conformal prediction** intervals for debris positions to provide distribution-free uncertainty quantification

### 4.3 Learning from Verifier Interventions

The verifier generates rich data about when and why the RL agent's proposals are unsafe. This data can be used to:

- **Fine-tune the RL agent** using verifier interventions as safety-aware rewards (safe RL via verifier feedback)
- **Identify systematic failure modes** in the RL policy and target them with curriculum learning
- **Generate adversarial training scenarios** that stress-test the RL agent in regions where the verifier frequently intervenes
- **Compute a safety-awareness score** for the RL agent based on the frequency and severity of verifier interventions

### 4.4 Continuous Action Spaces

The current framework operates with a 9-action discrete action space. Extending to continuous action spaces requires:

- **Set-based verification:** Instead of checking a single action, the verifier must reason about continuous action sets
- **Control barrier functions (CBFs):** Replace discrete rule checks with continuous safety certificates that define the set of safe actions
- **Differentiable safety layers:** Integrate the verifier as a differentiable layer in the neural policy, enabling end-to-end training with safety constraints
- **Approximate shielding:** Use relaxed safety constraints that are computationally tractable for continuous spaces while maintaining formal guarantees

### 4.5 Multi-Agent Safety Verification

Extending the framework to multi-spacecraft scenarios introduces:

- **Inter-agent safety constraints:** Spacecraft must avoid each other in addition to debris
- **Distributed verification:** Each agent runs a local verifier with shared safety constraints
- **Communication-aware safety:** The verifier must account for communication delays and potential message loss
- **Cooperative escape:** When one agent enters escape mode, nearby agents must adjust their behavior to avoid creating new hazards

### 4.6 Real-Time and Embedded Deployment

For deployment on real spacecraft, the framework must be adapted for:

- **Hard real-time constraints:** Verification must complete within a guaranteed time bound
- **Radiation-hardened hardware:** Limited computational resources require optimized verification algorithms
- **Memory-bounded operation:** The trap detector's position history must be bounded
- **Watchdog integration:** The verifier should be integrated with hardware watchdog timers for maximum reliability
- **Formal worst-case execution time (WCET) analysis:** Prove that verification always completes within the control cycle time

### 4.7 Domain Transfer

The neuro-symbolic verification architecture is domain-independent. Future work should:

- **Abstract the framework** into a domain-independent library with pluggable environment models, safety rules, and escape policies
- **Apply the framework** to other safety-critical domains:
  - Autonomous vehicle navigation (replace debris with pedestrians and vehicles)
  - Surgical robot control (replace debris with anatomical structures)
  - Drone delivery (replace debris with buildings and no-fly zones)
  - Nuclear reactor control (replace debris with temperature and pressure thresholds)
- **Evaluate transferability:** How much of the safety architecture can be reused across domains?

### 4.8 Human-AI Collaboration in Safety

The current framework is fully autonomous. Future work should explore:

- **Human-in-the-loop verification:** Present the verifier's reasoning to a human operator for critical decisions
- **Adjustable autonomy:** Allow the human operator to adjust safety thresholds based on mission priorities
- **Explainability for operators:** Generate explanations tailored to different audiences (engineers, operators, regulators)
- **Trust calibration:** Help the human operator understand when the verifier is confident vs. uncertain

---

## 5. Key References

### Neuro-Symbolic AI

- Garcez, A. S., Lamb, L. C. (2023). *Neurosymbolic AI: The 3rd Wave*. Artificial Intelligence Review.
- Raaijmakers, S. (2022). *Neurosymbolic AI: When Deep Learning Meets Symbolic Reasoning*. Manning Publications.
- d'Avila Garcez, A. S., et al. (2019). *Neurosymbolic AI: The 3rd Wave*. KI - Künstliche Intelligenz.
- Sarker, M. K., et al. (2021). *Neuro-Symbolic Artificial Intelligence: Current Trends*. AAAI Spring Symposium.

### Runtime Verification and Shielding

- Falcone, Y., et al. (2011). *Runtime Verification: A Tutorial Introduction*. Lecture Notes in Computer Science.
- Alshiekh, M., et al. (2018). *Safe Reinforcement Learning via Shielding*. AAAI Conference on Artificial Intelligence.
- Könighofer, B., et al. (2017). *Shield Synthesis*. Formal Methods in System Design.
- Jansen, N., et al. (2020). *Safe Reinforcement Learning Using Probabilistic Shields*. International Conference on Quantitative Evaluation of Systems.
- Bartocci, E., et al. (2018). *Introduction to Runtime Verification*. Lectures on Runtime Verification.

### Safety-Critical AI

- Amodei, D., et al. (2016). *Concrete Problems in AI Safety*. arXiv preprint.
- Varshney, K. R. (2019). *Engineering Safety in Machine Learning*. IEEE IT Professional.
- Shalev-Shwartz, S., et al. (2017). *On a Formal Model of Safe and Scalable Self-driving Cars*. arXiv preprint.
- Koopman, P., Wagner, M. (2016). *Autonomous Vehicle Safety: An Interdisciplinary Challenge*. IEEE Intelligent Transportation Systems Magazine.

### Formal Methods for AI Safety

- Dreossi, T., et al. (2017). *Compositional Falsification of Cyber-Physical Systems with Machine Learning Components*. NASA Formal Methods Symposium.
- Zhu, H., et al. (2019). *Safety Assurance of Learning-Based Autonomous Systems*. ACM SIGBED Review.
- Phan, D., et al. (2020). *Neural Network Certification with Neural Spurious Verification*. AAAI.

### Safe Reinforcement Learning

- Garcıa, J., Fernández, F. (2015). *A Comprehensive Survey on Safe Reinforcement Learning*. Journal of Machine Learning Research.
- Pecka, M., Svoboda, T. (2014). *Safe Exploration Techniques for Reinforcement Learning — An Overview*. International Workshop on Modelling and Simulation for Autonomous Systems.
- Wachi, A., Sui, Y. (2020). *Safe Reinforcement Learning in Constrained Markov Decision Processes*. ICML.

---

## 6. Contribution Taxonomy

This framework contributes to several overlapping research areas:

```
Neuro-Symbolic AI
├── Decision-time verification pattern
├── Veto authority principle for symbolic components
└── Trap detection and escape mode for neuro-symbolic systems

Runtime Verification
├── Active runtime enforcement (shielding) for RL
├── Multi-step predictive verification
└── Trap-aware runtime monitoring

Safe Reinforcement Learning
├── Pre-execution safety filtering
├── Safe replanning with hierarchical fallback
└── Emergency escape policy

Safety-Critical Systems
├── Orthogonal safety layer for AI systems
├── Explainable safety decisions
└── Assurance case pattern for neural + symbolic systems

Spacecraft Autonomy
├── Neuro-symbolic orbital debris avoidance
├── Runtime safety verification for autonomous maneuvers
└── Explainable autonomous spacecraft navigation
```

---

## 7. Open Questions

1. **Completeness of safety rules:** How can we guarantee that the set of safety rules is complete for the spacecraft navigation domain? Are there unsafe states that no current rule catches?

2. **Verifier overhead scaling:** How does verification time scale with the number of debris objects, prediction horizon, and world size? At what point does verification become the bottleneck?

3. **RL agent learning under verification:** Does the RL agent learn to avoid proposing actions that the verifier will reject? If so, does this mean the verifier is "teaching" safety to the neural policy?

4. **Verification-consistent training:** Can we train the RL agent with knowledge of the verifier, so it learns to only propose actions that pass verification? Would this improve or harm overall performance?

5. **Formal verification gap:** What is the gap between the hand-coded safety rules and formal safety specifications written in temporal logic? Can we automatically derive rules from formal specifications?

6. **Multi-objective safety:** How should the verifier handle conflicting safety objectives (e.g., maintaining safe distance from debris vs. avoiding boundary violation when debris pushes the spacecraft toward a wall)?

7. **Escape policy optimality:** Is the grid-based safest-region computation optimal? Can we use potential fields or other continuous methods for more efficient escape computation?

8. **Verification under uncertainty:** How should the verifier handle sensor noise and model uncertainty? Should it be conservative (reject actions that are probably safe) or permissive (accept actions that are probably safe)?

These questions represent productive directions for future research extending this framework.
