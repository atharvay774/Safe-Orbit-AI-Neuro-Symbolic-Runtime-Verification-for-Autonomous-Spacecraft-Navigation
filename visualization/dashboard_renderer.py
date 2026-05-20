"""
Dashboard Renderer for Neuro-Symbolic Spacecraft Navigation.

Generates a comprehensive multi-panel dashboard combining
trajectory, safety metrics, velocity, and risk visualization
into a single publication-quality figure.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from typing import Dict, Any, List, Optional, Tuple

import matplotlib.font_manager as fm

# Robust font loading: Noto Sans SC (variable) may fail on some matplotlib versions;
# fall back to SarasaMonoSC-Regular which also supports CJK characters.
_CJK_FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/chinese/NotoSansSC[wght].ttf',
    '/usr/share/fonts/truetype/chinese/SarasaMonoSC-Regular.ttf',
    '/usr/share/fonts/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf',
]
_cjk_font_name = None
for _fp in _CJK_FONT_CANDIDATES:
    try:
        fm.fontManager.addfont(_fp)
        _cjk_font_name = fm.FontProperties(fname=_fp).get_name()
        break
    except Exception:
        continue

try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
except Exception:
    pass

_sans_fonts = []
if _cjk_font_name:
    _sans_fonts.append(_cjk_font_name)
_sans_fonts.append('DejaVu Sans')
plt.rcParams['font.sans-serif'] = _sans_fonts
plt.rcParams['axes.unicode_minus'] = False


class DashboardRenderer:
    """
    Multi-panel dashboard renderer.

    Creates a 2x2 dashboard combining:
    1. Trajectory plot with debris and interventions
    2. Distance to target over time
    3. Minimum debris distance over time (with safety threshold)
    4. Risk score over time
    """

    def __init__(
        self,
        world_size: Tuple[float, float] = (10.0, 10.0),
        safety_radius: float = 1.5,
        target_position: np.ndarray = None,
        figure_size: Tuple[int, int] = (16, 12),
        dpi: int = 100,
        output_dir: str = "outputs/plots"
    ):
        self.world_size = world_size
        self.safety_radius = safety_radius
        self.target_position = target_position if target_position is not None else np.array([9.0, 9.0])
        self.figure_size = figure_size
        self.dpi = dpi
        self.output_dir = output_dir

    def _compute_distance_to_target(
        self,
        spacecraft_positions: List[np.ndarray]
    ) -> List[float]:
        """Compute Euclidean distance to target at each step."""
        distances = []
        for pos in spacecraft_positions:
            dist = np.linalg.norm(np.array(pos) - self.target_position)
            distances.append(float(dist))
        return distances

    def _compute_min_debris_distance(
        self,
        spacecraft_positions: List[np.ndarray],
        debris_history: Optional[List[List[np.ndarray]]] = None,
        debris_final_positions: Optional[List[np.ndarray]] = None
    ) -> List[float]:
        """
        Compute minimum distance from spacecraft to any debris at each step.

        Uses debris_history (time-varying) if available, otherwise
        falls back to static debris_final_positions.
        """
        min_distances = []

        for step, pos in enumerate(spacecraft_positions):
            pos_arr = np.array(pos)

            if debris_history and step < len(debris_history):
                debris_list = debris_history[step]
            elif debris_final_positions:
                debris_list = debris_final_positions
            else:
                min_distances.append(float('inf'))
                continue

            if not debris_list:
                min_distances.append(float('inf'))
                continue

            distances = [np.linalg.norm(pos_arr - np.array(d)) for d in debris_list]
            min_distances.append(float(min(distances)))

        return min_distances

    def _compute_risk_scores(
        self,
        min_debris_distances: List[float],
        safety_radius: float,
        collision_radius: float = 0.3
    ) -> List[float]:
        """Compute risk score from minimum debris distances."""
        risk_scores = []
        for d in min_debris_distances:
            if d == float('inf'):
                risk_scores.append(0.0)
            elif d < collision_radius:
                risk_scores.append(1.0)
            elif d < safety_radius:
                risk = 1.0 - (d - collision_radius) / (safety_radius - collision_radius)
                risk_scores.append(float(risk))
            else:
                risk_scores.append(0.0)
        return risk_scores

    def render_dashboard(
        self,
        spacecraft_positions: List[np.ndarray],
        spacecraft_velocities: Optional[List[np.ndarray]] = None,
        debris_final_positions: Optional[List[np.ndarray]] = None,
        debris_history: Optional[List[List[np.ndarray]]] = None,
        intervention_steps: Optional[List[int]] = None,
        distance_to_target: Optional[List[float]] = None,
        min_debris_distance: Optional[List[float]] = None,
        risk_scores: Optional[List[float]] = None,
        rewards: Optional[List[float]] = None,
        title: str = "Mission Dashboard",
        filename: Optional[str] = None
    ) -> str:
        """
        Render a 4-panel dashboard.

        Panels:
            1. Top-left:   Trajectory & safety zones
            2. Top-right:  Distance to target over time
            3. Bottom-left: Min debris distance over time
            4. Bottom-right: Risk score over time

        Args:
            spacecraft_positions: Spacecraft position at each step
            spacecraft_velocities: Spacecraft velocity at each step
            debris_final_positions: Final debris positions (for trajectory panel)
            debris_history: Debris positions at each step (for metric computation)
            intervention_steps: Steps where verifier intervened
            distance_to_target: Pre-computed distance to target per step
            min_debris_distance: Pre-computed min debris distance per step
            risk_scores: Pre-computed risk scores per step
            rewards: Reward values per step
            title: Dashboard title
            filename: Output filename

        Returns:
            Path to saved dashboard image
        """
        os.makedirs(self.output_dir, exist_ok=True)

        if intervention_steps is None:
            intervention_steps = []

        num_steps = len(spacecraft_positions)
        steps = list(range(num_steps))
        intervention_set = set(intervention_steps)

        # Compute metrics if not provided
        if distance_to_target is None:
            distance_to_target = self._compute_distance_to_target(spacecraft_positions)

        if min_debris_distance is None:
            min_debris_distance = self._compute_min_debris_distance(
                spacecraft_positions, debris_history, debris_final_positions
            )

        if risk_scores is None:
            risk_scores = self._compute_risk_scores(
                min_debris_distance, self.safety_radius
            )

        # Cap inf values for plotting
        plot_min_debris = [
            min(d, self.safety_radius * 3) if d != float('inf')
            else self.safety_radius * 3
            for d in min_debris_distance
        ]

        fig, axes = plt.subplots(2, 2, figsize=self.figure_size, dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

        debris_colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

        # ============================================================
        # Panel 1: Trajectory & Safety Zones
        # ============================================================
        ax1 = axes[0, 0]
        ax1.set_xlim(-0.5, self.world_size[0] + 0.5)
        ax1.set_ylim(-0.5, self.world_size[1] + 0.5)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_title('Trajectory & Safety Zones', fontsize=11, fontweight='bold')
        ax1.set_xlabel('X', fontsize=10)
        ax1.set_ylabel('Y', fontsize=10)

        rect = patches.Rectangle(
            (0, 0), self.world_size[0], self.world_size[1],
            linewidth=1, edgecolor='black', facecolor='lightyellow', alpha=0.3
        )
        ax1.add_patch(rect)

        # Debris
        if debris_final_positions:
            for i, dpos in enumerate(debris_final_positions):
                color = debris_colors[i % len(debris_colors)]
                ax1.plot(dpos[0], dpos[1], 's', color=color, markersize=8)
                circle = patches.Circle(
                    dpos, self.safety_radius,
                    linewidth=1, edgecolor=color,
                    facecolor=color, alpha=0.1
                )
                ax1.add_patch(circle)

        # Target
        ax1.plot(
            self.target_position[0], self.target_position[1], '*',
            color='gold', markersize=15, markeredgecolor='orange',
            markeredgewidth=1, zorder=5
        )

        # Trajectory with gradient
        if spacecraft_positions:
            positions = np.array(spacecraft_positions)

            # Gradient-colored path
            for i in range(1, len(positions)):
                alpha = 0.2 + 0.8 * (i / len(positions))
                ax1.plot(
                    positions[i - 1:i + 1, 0], positions[i - 1:i + 1, 1],
                    '-', color='steelblue', alpha=alpha, linewidth=1.5
                )

            # Start
            ax1.plot(
                positions[0, 0], positions[0, 1], 'go', markersize=10,
                markeredgecolor='darkgreen', markeredgewidth=1.5, zorder=5
            )
            # End
            ax1.plot(
                positions[-1, 0], positions[-1, 1], 'b^', markersize=10,
                markeredgecolor='darkblue', markeredgewidth=1.5, zorder=5
            )

        # Intervention markers on trajectory
        if intervention_steps and spacecraft_positions:
            for step in intervention_steps:
                if step < len(spacecraft_positions):
                    pos = spacecraft_positions[step]
                    ax1.plot(
                        pos[0], pos[1], 'x', color='red',
                        markersize=10, markeredgewidth=2, zorder=6
                    )

        # ============================================================
        # Panel 2: Distance to Target
        # ============================================================
        ax2 = axes[0, 1]
        ax2.plot(steps, distance_to_target, '-', color='steelblue', linewidth=1.5)
        ax2.axhline(
            y=0.5, color='green', linestyle='--', alpha=0.5,
            label='Target Tolerance'
        )

        # Highlight intervention steps
        for step in intervention_steps:
            if step < len(distance_to_target):
                ax2.axvline(x=step, color='red', alpha=0.15, linewidth=1)

        ax2.set_title('Distance to Target', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Step', fontsize=10)
        ax2.set_ylabel('Distance', fontsize=10)
        ax2.legend(loc='best', fontsize=8)
        ax2.grid(True, alpha=0.3, linestyle='--')

        # ============================================================
        # Panel 3: Min Debris Distance
        # ============================================================
        ax3 = axes[1, 0]
        ax3.plot(steps, plot_min_debris, '-', color='darkorange', linewidth=1.5)
        ax3.axhline(
            y=self.safety_radius, color='red', linestyle='--', alpha=0.7,
            label=f'Safety Radius ({self.safety_radius})'
        )
        ax3.fill_between(
            steps, 0, self.safety_radius,
            alpha=0.1, color='red', label='Danger Zone'
        )

        # Highlight intervention steps
        for step in intervention_steps:
            ax3.axvline(x=step, color='red', alpha=0.15, linewidth=1)

        # Mark actual violations
        for i, d in enumerate(min_debris_distance):
            if d < self.safety_radius:
                ax3.plot(i, d, 'rv', markersize=5, alpha=0.7)

        ax3.set_title('Min Distance to Debris', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Step', fontsize=10)
        ax3.set_ylabel('Distance', fontsize=10)
        ax3.legend(loc='best', fontsize=8)
        ax3.grid(True, alpha=0.3, linestyle='--')

        # ============================================================
        # Panel 4: Risk Score Over Time
        # ============================================================
        ax4 = axes[1, 1]
        ax4.plot(steps, risk_scores, '-', color='crimson', linewidth=1.5)
        ax4.fill_between(steps, 0, risk_scores, alpha=0.2, color='red')

        # Highlight intervention steps
        for step in intervention_steps:
            ax4.axvline(x=step, color='red', alpha=0.15, linewidth=1)

        # Risk thresholds
        ax4.axhline(y=0.5, color='orange', linestyle=':', alpha=0.5,
                     label='Medium Risk')
        ax4.axhline(y=0.8, color='red', linestyle=':', alpha=0.5,
                     label='High Risk')

        ax4.set_title('Risk Score Over Time', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Step', fontsize=10)
        ax4.set_ylabel('Risk Score', fontsize=10)
        ax4.set_ylim(-0.05, 1.05)
        ax4.legend(loc='best', fontsize=8)
        ax4.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if filename is None:
            filename = "mission_dashboard.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath

    def render_extended_dashboard(
        self,
        spacecraft_positions: List[np.ndarray],
        spacecraft_velocities: Optional[List[np.ndarray]] = None,
        debris_final_positions: Optional[List[np.ndarray]] = None,
        debris_history: Optional[List[List[np.ndarray]]] = None,
        intervention_steps: Optional[List[int]] = None,
        distance_to_target: Optional[List[float]] = None,
        min_debris_distance: Optional[List[float]] = None,
        risk_scores: Optional[List[float]] = None,
        rewards: Optional[List[float]] = None,
        title: str = "Extended Mission Dashboard",
        filename: Optional[str] = None
    ) -> str:
        """
        Render a 3x2 extended dashboard with additional panels.

        Panels:
            1. Trajectory & safety zones
            2. Distance to target
            3. Min debris distance
            4. Risk score
            5. Velocity magnitude over time
            6. Cumulative reward over time

        Args:
            spacecraft_positions: Spacecraft position at each step
            spacecraft_velocities: Spacecraft velocity at each step
            debris_final_positions: Final debris positions
            debris_history: Debris positions at each step
            intervention_steps: Steps where verifier intervened
            distance_to_target: Pre-computed distance to target
            min_debris_distance: Pre-computed min debris distance
            risk_scores: Pre-computed risk scores
            rewards: Reward values per step
            title: Dashboard title
            filename: Output filename

        Returns:
            Path to saved dashboard image
        """
        os.makedirs(self.output_dir, exist_ok=True)

        if intervention_steps is None:
            intervention_steps = []

        num_steps = len(spacecraft_positions)
        steps = list(range(num_steps))
        intervention_set = set(intervention_steps)

        # Compute metrics if not provided
        if distance_to_target is None:
            distance_to_target = self._compute_distance_to_target(spacecraft_positions)

        if min_debris_distance is None:
            min_debris_distance = self._compute_min_debris_distance(
                spacecraft_positions, debris_history, debris_final_positions
            )

        if risk_scores is None:
            risk_scores = self._compute_risk_scores(
                min_debris_distance, self.safety_radius
            )

        plot_min_debris = [
            min(d, self.safety_radius * 3) if d != float('inf')
            else self.safety_radius * 3
            for d in min_debris_distance
        ]

        fig, axes = plt.subplots(3, 2, figsize=(16, 18), dpi=self.dpi)
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.99)

        debris_colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

        # Panel 1: Trajectory
        ax1 = axes[0, 0]
        ax1.set_xlim(-0.5, self.world_size[0] + 0.5)
        ax1.set_ylim(-0.5, self.world_size[1] + 0.5)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_title('Trajectory & Safety Zones', fontsize=11, fontweight='bold')
        ax1.set_xlabel('X', fontsize=10)
        ax1.set_ylabel('Y', fontsize=10)

        rect = patches.Rectangle(
            (0, 0), self.world_size[0], self.world_size[1],
            linewidth=1, edgecolor='black', facecolor='lightyellow', alpha=0.3
        )
        ax1.add_patch(rect)

        if debris_final_positions:
            for i, dpos in enumerate(debris_final_positions):
                color = debris_colors[i % len(debris_colors)]
                ax1.plot(dpos[0], dpos[1], 's', color=color, markersize=8)
                circle = patches.Circle(
                    dpos, self.safety_radius,
                    linewidth=1, edgecolor=color,
                    facecolor=color, alpha=0.1
                )
                ax1.add_patch(circle)

        ax1.plot(
            self.target_position[0], self.target_position[1], '*',
            color='gold', markersize=15, markeredgecolor='orange',
            markeredgewidth=1, zorder=5
        )

        if spacecraft_positions:
            positions = np.array(spacecraft_positions)
            for i in range(1, len(positions)):
                alpha = 0.2 + 0.8 * (i / len(positions))
                ax1.plot(
                    positions[i - 1:i + 1, 0], positions[i - 1:i + 1, 1],
                    '-', color='steelblue', alpha=alpha, linewidth=1.5
                )
            ax1.plot(positions[0, 0], positions[0, 1], 'go', markersize=10,
                     markeredgecolor='darkgreen', markeredgewidth=1.5, zorder=5)
            ax1.plot(positions[-1, 0], positions[-1, 1], 'b^', markersize=10,
                     markeredgecolor='darkblue', markeredgewidth=1.5, zorder=5)

        if intervention_steps and spacecraft_positions:
            for step in intervention_steps:
                if step < len(spacecraft_positions):
                    pos = spacecraft_positions[step]
                    ax1.plot(pos[0], pos[1], 'x', color='red',
                             markersize=10, markeredgewidth=2, zorder=6)

        # Panel 2: Distance to Target
        ax2 = axes[0, 1]
        ax2.plot(steps, distance_to_target, '-', color='steelblue', linewidth=1.5)
        ax2.axhline(y=0.5, color='green', linestyle='--', alpha=0.5,
                     label='Target Tolerance')
        for step in intervention_steps:
            if step < len(distance_to_target):
                ax2.axvline(x=step, color='red', alpha=0.15, linewidth=1)
        ax2.set_title('Distance to Target', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Step', fontsize=10)
        ax2.set_ylabel('Distance', fontsize=10)
        ax2.legend(loc='best', fontsize=8)
        ax2.grid(True, alpha=0.3, linestyle='--')

        # Panel 3: Min Debris Distance
        ax3 = axes[1, 0]
        ax3.plot(steps, plot_min_debris, '-', color='darkorange', linewidth=1.5)
        ax3.axhline(y=self.safety_radius, color='red', linestyle='--', alpha=0.7,
                     label=f'Safety Radius ({self.safety_radius})')
        ax3.fill_between(steps, 0, self.safety_radius, alpha=0.1, color='red',
                         label='Danger Zone')
        for step in intervention_steps:
            ax3.axvline(x=step, color='red', alpha=0.15, linewidth=1)
        for i, d in enumerate(min_debris_distance):
            if d < self.safety_radius:
                ax3.plot(i, d, 'rv', markersize=5, alpha=0.7)
        ax3.set_title('Min Distance to Debris', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Step', fontsize=10)
        ax3.set_ylabel('Distance', fontsize=10)
        ax3.legend(loc='best', fontsize=8)
        ax3.grid(True, alpha=0.3, linestyle='--')

        # Panel 4: Risk Score
        ax4 = axes[1, 1]
        ax4.plot(steps, risk_scores, '-', color='crimson', linewidth=1.5)
        ax4.fill_between(steps, 0, risk_scores, alpha=0.2, color='red')
        for step in intervention_steps:
            ax4.axvline(x=step, color='red', alpha=0.15, linewidth=1)
        ax4.axhline(y=0.5, color='orange', linestyle=':', alpha=0.5,
                     label='Medium Risk')
        ax4.axhline(y=0.8, color='red', linestyle=':', alpha=0.5,
                     label='High Risk')
        ax4.set_title('Risk Score Over Time', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Step', fontsize=10)
        ax4.set_ylabel('Risk Score', fontsize=10)
        ax4.set_ylim(-0.05, 1.05)
        ax4.legend(loc='best', fontsize=8)
        ax4.grid(True, alpha=0.3, linestyle='--')

        # Panel 5: Velocity Magnitude
        ax5 = axes[2, 0]
        if spacecraft_velocities:
            speed_values = [np.linalg.norm(np.array(v)) for v in spacecraft_velocities]
            ax5.plot(steps[:len(speed_values)], speed_values, '-',
                     color='teal', linewidth=1.5)
            ax5.fill_between(steps[:len(speed_values)], 0, speed_values,
                             alpha=0.15, color='teal')
            for step in intervention_steps:
                if step < len(speed_values):
                    ax5.axvline(x=step, color='red', alpha=0.15, linewidth=1)
        else:
            ax5.text(0.5, 0.5, 'No velocity data', transform=ax5.transAxes,
                     ha='center', va='center', fontsize=12, color='gray')
        ax5.set_title('Velocity Magnitude', fontsize=11, fontweight='bold')
        ax5.set_xlabel('Step', fontsize=10)
        ax5.set_ylabel('Speed', fontsize=10)
        ax5.grid(True, alpha=0.3, linestyle='--')

        # Panel 6: Cumulative Reward
        ax6 = axes[2, 1]
        if rewards:
            cumulative_rewards = np.cumsum(rewards)
            ax6.plot(steps[:len(rewards)], rewards, '-',
                     color='gray', linewidth=1, alpha=0.5, label='Step Reward')
            ax6_twin = ax6.twinx()
            ax6_twin.plot(steps[:len(cumulative_rewards)], cumulative_rewards,
                          '-', color='green', linewidth=1.5, label='Cumulative')
            ax6_twin.set_ylabel('Cumulative Reward', fontsize=10, color='green')
            ax6_twin.tick_params(axis='y', labelcolor='green')

            for step in intervention_steps:
                if step < len(rewards):
                    ax6.axvline(x=step, color='red', alpha=0.15, linewidth=1)

            # Combine legends from both axes
            lines1, labels1 = ax6.get_legend_handles_labels()
            lines2, labels2 = ax6_twin.get_legend_handles_labels()
            ax6.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=8)
        else:
            ax6.text(0.5, 0.5, 'No reward data', transform=ax6.transAxes,
                     ha='center', va='center', fontsize=12, color='gray')
        ax6.set_title('Reward Over Time', fontsize=11, fontweight='bold')
        ax6.set_xlabel('Step', fontsize=10)
        ax6.set_ylabel('Step Reward', fontsize=10)
        ax6.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout(rect=[0, 0, 1, 0.97])

        if filename is None:
            filename = "extended_mission_dashboard.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath
