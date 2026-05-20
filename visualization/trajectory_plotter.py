"""
Trajectory Plotter for Neuro-Symbolic Spacecraft Navigation.

Generates static trajectory plots showing:
- Spacecraft path through the environment
- Debris positions and safety radii
- Target location
- Intervention markers where verifier rejected actions
- Step-by-step position markers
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


class TrajectoryPlotter:
    """
    Generates trajectory visualization plots.

    Creates publication-quality plots showing the spacecraft's
    navigation trajectory, debris positions, safety zones,
    and verifier intervention points.
    """

    def __init__(
        self,
        world_size: Tuple[float, float] = (10.0, 10.0),
        safety_radius: float = 1.5,
        target_position: np.ndarray = None,
        figure_size: Tuple[int, int] = (12, 10),
        dpi: int = 100,
        output_dir: str = "outputs/plots"
    ):
        self.world_size = world_size
        self.safety_radius = safety_radius
        self.target_position = target_position if target_position is not None else np.array([9.0, 9.0])
        self.figure_size = figure_size
        self.dpi = dpi
        self.output_dir = output_dir

    def plot_trajectory(
        self,
        spacecraft_positions: List[np.ndarray],
        debris_positions_list: List[List[np.ndarray]],
        intervention_positions: List[np.ndarray],
        title: str = "Neuro-Symbolic Spacecraft Navigation Trajectory",
        filename: Optional[str] = None,
        show_safety_radius: bool = True,
        show_step_markers: bool = True
    ) -> str:
        """
        Generate trajectory plot.

        Args:
            spacecraft_positions: List of spacecraft positions over time
            debris_positions_list: List of debris position lists (one per step or final)
            intervention_positions: Positions where verifier intervened
            title: Plot title
            filename: Output filename
            show_safety_radius: Whether to show debris safety circles
            show_step_markers: Whether to show step number markers

        Returns:
            Path to saved plot file
        """
        os.makedirs(self.output_dir, exist_ok=True)

        fig, ax = plt.subplots(1, 1, figsize=self.figure_size, dpi=self.dpi)

        # World boundaries
        ax.set_xlim(-0.5, self.world_size[0] + 0.5)
        ax.set_ylim(-0.5, self.world_size[1] + 0.5)
        ax.set_aspect('equal')

        # Grid
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlabel('X Position', fontsize=12)
        ax.set_ylabel('Y Position', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # World boundary box
        rect = patches.Rectangle(
            (0, 0), self.world_size[0], self.world_size[1],
            linewidth=2, edgecolor='black', facecolor='lightyellow', alpha=0.3
        )
        ax.add_patch(rect)

        # Plot debris (use last known positions if available)
        if debris_positions_list:
            final_debris = debris_positions_list[-1] if debris_positions_list else []
            colors_debris = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

            for i, dpos in enumerate(final_debris):
                color = colors_debris[i % len(colors_debris)]
                ax.plot(dpos[0], dpos[1], 's', color=color, markersize=10,
                        label=f'Debris {i}')

                # Safety radius
                if show_safety_radius:
                    circle = patches.Circle(
                        dpos, self.safety_radius,
                        linewidth=1.5, edgecolor=color,
                        facecolor=color, alpha=0.1
                    )
                    ax.add_patch(circle)

        # Plot target
        ax.plot(
            self.target_position[0], self.target_position[1], '*',
            color='gold', markersize=20, markeredgecolor='orange',
            markeredgewidth=1.5, zorder=5
        )
        target_circle = patches.Circle(
            self.target_position, 0.5,
            linewidth=1.5, edgecolor='gold',
            facecolor='gold', alpha=0.2
        )
        ax.add_patch(target_circle)
        ax.annotate(
            'TARGET', self.target_position,
            textcoords="offset points", xytext=(10, 10),
            fontsize=10, fontweight='bold', color='orange'
        )

        # Plot spacecraft trajectory
        if spacecraft_positions:
            positions = np.array(spacecraft_positions)

            # Trajectory line with color gradient
            for i in range(1, len(positions)):
                alpha = 0.3 + 0.7 * (i / len(positions))
                ax.plot(
                    positions[i - 1:i + 1, 0], positions[i - 1:i + 1, 1],
                    '-', color='blue', alpha=alpha, linewidth=1.5
                )

            # Step markers
            if show_step_markers:
                marker_interval = max(1, len(positions) // 20)
                for i in range(0, len(positions), marker_interval):
                    ax.plot(
                        positions[i, 0], positions[i, 1], 'o',
                        color='blue', markersize=4, alpha=0.5
                    )
                    if i % (marker_interval * 2) == 0:
                        ax.annotate(
                            str(i), positions[i],
                            textcoords="offset points", xytext=(5, 5),
                            fontsize=7, color='blue', alpha=0.7
                        )

            # Start position
            ax.plot(
                positions[0, 0], positions[0, 1], 'go', markersize=12,
                markeredgecolor='darkgreen', markeredgewidth=2, zorder=5
            )
            ax.annotate(
                'START', positions[0],
                textcoords="offset points", xytext=(-30, -15),
                fontsize=10, fontweight='bold', color='darkgreen'
            )

            # End position
            ax.plot(
                positions[-1, 0], positions[-1, 1], 'b^', markersize=12,
                markeredgecolor='darkblue', markeredgewidth=2, zorder=5
            )

        # Plot intervention markers
        if intervention_positions:
            intv_positions = np.array(intervention_positions)
            ax.scatter(
                intv_positions[:, 0], intv_positions[:, 1],
                c='red', marker='x', s=100, linewidths=2,
                zorder=6, label='Verifier Intervention'
            )

        # Legend
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
                   markersize=10, label='Start'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='blue',
                   markersize=10, label='End'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                   markersize=15, label='Target'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='red',
                   markersize=8, label='Debris'),
            Line2D([0], [0], marker='x', color='red', markersize=10,
                   label='Intervention', linewidth=0),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.9)

        plt.tight_layout()

        if filename is None:
            filename = "trajectory_plot.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath

    def plot_trajectory_with_debris_trails(
        self,
        spacecraft_positions: List[np.ndarray],
        debris_history: List[List[np.ndarray]],
        intervention_positions: List[np.ndarray],
        title: str = "Trajectory with Debris Movement",
        filename: Optional[str] = None
    ) -> str:
        """
        Plot trajectory showing debris movement trails.

        Args:
            spacecraft_positions: Spacecraft positions over time
            debris_history: Debris positions at each time step
            intervention_positions: Positions where verifier intervened
            title: Plot title
            filename: Output filename

        Returns:
            Path to saved plot file
        """
        os.makedirs(self.output_dir, exist_ok=True)

        fig, ax = plt.subplots(1, 1, figsize=self.figure_size, dpi=self.dpi)

        ax.set_xlim(-0.5, self.world_size[0] + 0.5)
        ax.set_ylim(-0.5, self.world_size[1] + 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlabel('X Position', fontsize=12)
        ax.set_ylabel('Y Position', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        rect = patches.Rectangle(
            (0, 0), self.world_size[0], self.world_size[1],
            linewidth=2, edgecolor='black', facecolor='lightyellow', alpha=0.3
        )
        ax.add_patch(rect)

        # Plot debris trails
        if debris_history:
            num_debris = len(debris_history[0]) if debris_history else 0
            colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

            for d_idx in range(num_debris):
                trail = np.array([
                    step[d_idx] for step in debris_history if d_idx < len(step)
                ])
                color = colors[d_idx % len(colors)]

                # Trail line
                ax.plot(trail[:, 0], trail[:, 1], '-', color=color, alpha=0.3,
                        linewidth=1)

                # Trail start (hollow marker)
                ax.plot(trail[0, 0], trail[0, 1], 'o', color=color, markersize=6,
                        markerfacecolor='none', markeredgewidth=1.5, alpha=0.6)

                # Final position
                ax.plot(trail[-1, 0], trail[-1, 1], 's', color=color, markersize=10)

                # Safety radius around final position
                circle = patches.Circle(
                    trail[-1], self.safety_radius,
                    linewidth=1.5, edgecolor=color,
                    facecolor=color, alpha=0.1
                )
                ax.add_patch(circle)

                # Label
                ax.annotate(
                    f'D{d_idx}', trail[-1],
                    textcoords="offset points", xytext=(8, 8),
                    fontsize=8, color=color, fontweight='bold'
                )

        # Target
        ax.plot(
            self.target_position[0], self.target_position[1], '*',
            color='gold', markersize=20, markeredgecolor='orange',
            markeredgewidth=1.5, zorder=5
        )
        target_circle = patches.Circle(
            self.target_position, 0.5,
            linewidth=1.5, edgecolor='gold',
            facecolor='gold', alpha=0.15
        )
        ax.add_patch(target_circle)
        ax.annotate(
            'TARGET', self.target_position,
            textcoords="offset points", xytext=(10, 10),
            fontsize=10, fontweight='bold', color='orange'
        )

        # Spacecraft
        if spacecraft_positions:
            positions = np.array(spacecraft_positions)
            ax.plot(positions[:, 0], positions[:, 1], '-', color='blue',
                    linewidth=2, alpha=0.8)
            ax.plot(
                positions[0, 0], positions[0, 1], 'go', markersize=12,
                markeredgecolor='darkgreen', markeredgewidth=2
            )
            ax.plot(
                positions[-1, 0], positions[-1, 1], 'b^', markersize=12,
                markeredgecolor='darkblue', markeredgewidth=2
            )

        # Interventions
        if intervention_positions:
            intv = np.array(intervention_positions)
            ax.scatter(
                intv[:, 0], intv[:, 1],
                c='red', marker='x', s=100, linewidths=2, zorder=6
            )

        # Legend
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
                   markersize=10, label='Start'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='blue',
                   markersize=10, label='End'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                   markersize=15, label='Target'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='red',
                   markersize=8, label='Debris (final)'),
            Line2D([0], [0], marker='x', color='red', markersize=10,
                   label='Intervention', linewidth=0),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
                  framealpha=0.9)

        plt.tight_layout()

        if filename is None:
            filename = "trajectory_with_debris.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath
