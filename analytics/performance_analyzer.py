"""
Performance Analyzer for Neuro-Symbolic Spacecraft Navigation.

Analyzes runtime performance characteristics of the
neuro-symbolic system including verifier overhead,
replanning efficiency, and real-time capability.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional
from analytics.metrics_engine import MissionMetrics


class PerformanceAnalyzer:
    """
    Runtime performance analysis engine.

    Analyzes the computational overhead of the symbolic
    verification layer and the efficiency of the overall
    neuro-symbolic architecture.
    """

    def __init__(self):
        self._step_times: List[float] = []
        self._verification_times: List[float] = []
        self._replan_times: List[float] = []

    def record_step_time(self, step_time_ms: float) -> None:
        """Record total step processing time."""
        self._step_times.append(step_time_ms)

    def record_verification_time(self, verification_time_ms: float) -> None:
        """Record verifier processing time."""
        self._verification_times.append(verification_time_ms)

    def record_replan_time(self, replan_time_ms: float) -> None:
        """Record replanning processing time."""
        self._replan_times.append(replan_time_ms)

    def analyze(self, metrics: MissionMetrics) -> Dict[str, Any]:
        """
        Analyze performance characteristics.

        Returns performance analysis dict with:
        - Real-time capability assessment
        - Verifier overhead analysis
        - Replanning efficiency
        - System bottleneck identification
        """
        analysis = {}

        # Step timing analysis
        if self._step_times:
            step_times = np.array(self._step_times)
            analysis["step_timing"] = {
                "avg_step_time_ms": float(np.mean(step_times)),
                "max_step_time_ms": float(np.max(step_times)),
                "min_step_time_ms": float(np.min(step_times)),
                "p95_step_time_ms": float(np.percentile(step_times, 95)),
                "p99_step_time_ms": float(np.percentile(step_times, 99)),
                "std_step_time_ms": float(np.std(step_times))
            }

        # Verification overhead
        if self._verification_times:
            vtimes = np.array(self._verification_times)
            analysis["verifier_overhead"] = {
                "avg_verification_time_ms": float(np.mean(vtimes)),
                "max_verification_time_ms": float(np.max(vtimes)),
                "p95_verification_time_ms": float(np.percentile(vtimes, 95)),
                "verification_overhead_pct": float(np.mean(vtimes) / max(np.mean(self._step_times), 0.001) * 100)
                    if self._step_times else 0.0
            }

        # Replanning efficiency
        analysis["replanning_efficiency"] = {
            "total_replans": metrics.total_replans,
            "successful_replans": metrics.successful_replans,
            "replan_success_rate": metrics.replan_success_rate,
            "replan_rate_per_step": metrics.total_replans / max(metrics.total_steps, 1)
        }

        if self._replan_times:
            rtimes = np.array(self._replan_times)
            analysis["replanning_efficiency"]["avg_replan_time_ms"] = float(np.mean(rtimes))

        # Safety architecture assessment
        analysis["safety_architecture"] = {
            "intervention_rate": metrics.intervention_rate,
            "rejection_ratio": metrics.rejection_ratio,
            "escape_activation_count": metrics.escape_activations,
            "safety_compliance_score": metrics.safety_compliance_score,
            "verifier_effectiveness": "HIGH" if metrics.safety_compliance_score >= 80 else
                                      ("MEDIUM" if metrics.safety_compliance_score >= 50 else "LOW")
        }

        # Real-time capability
        if self._step_times:
            avg_step = float(np.mean(self._step_times))
            analysis["real_time_capability"] = {
                "avg_step_time_ms": avg_step,
                "capable_10hz": avg_step < 100,
                "capable_1hz": avg_step < 1000,
                "assessment": "Real-time capable" if avg_step < 100 else
                             ("Near real-time" if avg_step < 500 else "Offline processing required")
            }

        # Bottleneck analysis
        analysis["bottlenecks"] = self._identify_bottlenecks(metrics, analysis)

        return analysis

    def _identify_bottlenecks(
        self,
        metrics: MissionMetrics,
        analysis: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Identify performance bottlenecks."""
        bottlenecks = []

        if metrics.rejection_ratio > 0.3:
            bottlenecks.append({
                "component": "RL Agent Policy",
                "issue": f"High rejection rate ({metrics.rejection_ratio:.1%})",
                "recommendation": "Improve RL policy training or adjust safety thresholds"
            })

        if metrics.intervention_rate > 0.2:
            bottlenecks.append({
                "component": "Safety Verifier",
                "issue": f"High intervention rate ({metrics.intervention_rate:.1%})",
                "recommendation": "Review safety constraints or improve agent awareness"
            })

        if self._verification_times and np.mean(self._verification_times) > 10:
            bottlenecks.append({
                "component": "Verifier Performance",
                "issue": f"Slow verification ({np.mean(self._verification_times):.1f}ms avg)",
                "recommendation": "Optimize constraint evaluation or reduce prediction horizon"
            })

        if metrics.escape_activations > 3:
            bottlenecks.append({
                "component": "Escape Policy",
                "issue": f"Frequent escape activations ({metrics.escape_activations})",
                "recommendation": "Improve RL policy to avoid trap conditions"
            })

        if not bottlenecks:
            bottlenecks.append({
                "component": "None",
                "issue": "No significant bottlenecks detected",
                "recommendation": "System operating within acceptable parameters"
            })

        return bottlenecks

    def format_analysis_report(self, analysis: Dict[str, Any]) -> str:
        """Format performance analysis as readable report."""
        lines = []
        lines.append("=" * 60)
        lines.append("PERFORMANCE ANALYSIS REPORT")
        lines.append("=" * 60)

        for section, data in analysis.items():
            if section == "bottlenecks":
                lines.append(f"\nBottleneck Analysis:")
                lines.append("-" * 40)
                for bn in data:
                    lines.append(f"  Component: {bn['component']}")
                    lines.append(f"    Issue: {bn['issue']}")
                    lines.append(f"    Recommendation: {bn['recommendation']}")
            elif isinstance(data, dict):
                lines.append(f"\n{section.replace('_', ' ').title()}:")
                lines.append("-" * 40)
                for key, value in data.items():
                    key_display = key.replace('_', ' ').title()
                    if isinstance(value, float):
                        lines.append(f"  {key_display}: {value:.4f}")
                    elif isinstance(value, bool):
                        lines.append(f"  {key_display}: {'Yes' if value else 'No'}")
                    else:
                        lines.append(f"  {key_display}: {value}")

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset performance analyzer."""
        self._step_times = []
        self._verification_times = []
        self._replan_times = []
