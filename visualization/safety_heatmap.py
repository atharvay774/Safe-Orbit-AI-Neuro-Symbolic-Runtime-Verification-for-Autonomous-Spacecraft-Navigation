"""
Safety Heatmap for Neuro-Symbolic Spacecraft Navigation.

Generates heatmaps showing spatial risk distribution across
the world, identifying unsafe regions based on debris positions
and safety radius constraints.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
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


class SafetyHeatmap:
    """
    Generates spatial risk/safety heatmaps.

    Computes a risk score for every point in the world based on
    proximity to debris and boundaries, then visualizes as a
    color heatmap overlaid on the world grid.
    """

    def __init__(
        self,
        world_size: Tuple[float, float] = (10.0, 10.0),
        safety_radius: float = 1.5,
        collision_radius: float = 0.3,
        figure_size: Tuple[int, int] = (10, 8),
        dpi: int = 100,
        output_dir: str = "outputs/plots"
    ):
        self.world_size = world_size
        self.safety_radius = safety_radius
        self.collision_radius = collision_radius
        self.figure_size = figure_size
        self.dpi = dpi
        self.output_dir = output_dir

    def compute_risk_grid(
        self,
        debris_positions: List[np.ndarray],
        resolution: int = 50
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute risk scores on a grid.

        The risk score at each point is determined by:
        - 1.0 if within collision radius of any debris (imminent collision)
        - Linearly decreasing from 1.0 to 0.0 between collision_radius
          and safety_radius from the nearest debris
        - Boundary proximity risk (0.5 scale) for points within 0.5
          units of the world boundary

        Args:
            debris_positions: Current debris positions
            resolution: Grid resolution (pixels per axis)

        Returns:
            (X, Y, risk_grid) meshgrid coordinates and risk values
        """
        x = np.linspace(0, self.world_size[0], resolution)
        y = np.linspace(0, self.world_size[1], resolution)
        X, Y = np.meshgrid(x, y)

        risk_grid = np.zeros_like(X)

        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], Y[i, j]])

                # Debris risk: find minimum distance to any debris
                min_debris_dist = float('inf')
                for dpos in debris_positions:
                    dist = np.linalg.norm(point - dpos)
                    min_debris_dist = min(min_debris_dist, dist)

                if min_debris_dist < self.collision_radius:
                    risk_grid[i, j] = 1.0
                elif min_debris_dist < self.safety_radius:
                    debris_risk = 1.0 - (
                        (min_debris_dist - self.collision_radius) /
                        (self.safety_radius - self.collision_radius)
                    )
                    risk_grid[i, j] = max(risk_grid[i, j], debris_risk)

                # Boundary risk
                min_boundary_dist = min(
                    point[0], point[1],
                    self.world_size[0] - point[0],
                    self.world_size[1] - point[1]
                )
                if min_boundary_dist < 0.5:
                    boundary_risk = 1.0 - (min_boundary_dist / 0.5)
                    risk_grid[i, j] = max(risk_grid[i, j], boundary_risk * 0.5)

        return X, Y, risk_grid

    def compute_risk_grid_vectorized(
        self,
        debris_positions: List[np.ndarray],
        resolution: int = 100
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute risk scores using vectorized numpy operations.

        Same semantics as compute_risk_grid but ~100x faster for
        high resolutions thanks to broadcasting.

        Args:
            debris_positions: Current debris positions
            resolution: Grid resolution (pixels per axis)

        Returns:
            (X, Y, risk_grid) meshgrid coordinates and risk values
        """
        x = np.linspace(0, self.world_size[0], resolution)
        y = np.linspace(0, self.world_size[1], resolution)
        X, Y = np.meshgrid(x, y)

        risk_grid = np.zeros_like(X)

        # Stack all debris positions into an array: shape (num_debris, 2)
        if debris_positions:
            debris_arr = np.array(debris_positions)  # (D, 2)

            # Compute distance from every grid point to every debris
            # X shape: (res, res), debris_arr shape: (D, 2)
            # distances shape: (res, res, D)
            dx = X[:, :, np.newaxis] - debris_arr[np.newaxis, np.newaxis, :, 0]
            dy = Y[:, :, np.newaxis] - debris_arr[np.newaxis, np.newaxis, :, 1]
            distances = np.sqrt(dx ** 2 + dy ** 2)

            # Minimum distance to any debris at each grid point
            min_debris_dist = np.min(distances, axis=2)  # (res, res)

            # Collision zone
            collision_mask = min_debris_dist < self.collision_radius
            risk_grid[collision_mask] = 1.0

            # Safety zone (between collision and safety radius)
            safety_mask = (
                (min_debris_dist >= self.collision_radius) &
                (min_debris_dist < self.safety_radius)
            )
            debris_risk = 1.0 - (
                (min_debris_dist - self.collision_radius) /
                (self.safety_radius - self.collision_radius)
            )
            risk_grid[safety_mask] = np.maximum(
                risk_grid[safety_mask], debris_risk[safety_mask]
            )

        # Boundary risk
        min_boundary_dist = np.minimum(
            np.minimum(X, Y),
            np.minimum(self.world_size[0] - X, self.world_size[1] - Y)
        )
        boundary_mask = min_boundary_dist < 0.5
        boundary_risk = (1.0 - min_boundary_dist / 0.5) * 0.5
        risk_grid[boundary_mask] = np.maximum(
            risk_grid[boundary_mask], boundary_risk[boundary_mask]
        )

        return X, Y, risk_grid

    def plot_heatmap(
        self,
        debris_positions: List[np.ndarray],
        spacecraft_position: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
        title: str = "Safety Risk Heatmap",
        filename: Optional[str] = None,
        resolution: int = 50,
        use_vectorized: bool = True
    ) -> str:
        """
        Generate and save safety risk heatmap.

        Args:
            debris_positions: Current debris positions
            spacecraft_position: Current spacecraft position
            target_position: Target position
            title: Plot title
            filename: Output filename
            resolution: Grid resolution
            use_vectorized: Use vectorized computation for speed

        Returns:
            Path to saved heatmap file
        """
        os.makedirs(self.output_dir, exist_ok=True)

        if use_vectorized:
            X, Y, risk_grid = self.compute_risk_grid_vectorized(
                debris_positions, resolution
            )
        else:
            X, Y, risk_grid = self.compute_risk_grid(
                debris_positions, resolution
            )

        fig, ax = plt.subplots(1, 1, figsize=self.figure_size, dpi=self.dpi)

        # Custom colormap: green (safe) -> yellow -> red (danger)
        colors_cmap = ['#2ecc71', '#f1c40f', '#e74c3c']
        cmap = LinearSegmentedColormap.from_list('safety', colors_cmap, N=256)

        im = ax.pcolormesh(X, Y, risk_grid, cmap=cmap, alpha=0.6, shading='auto')
        cbar = plt.colorbar(im, ax=ax, label='Risk Score', shrink=0.8)
        cbar.ax.tick_params(labelsize=9)

        # Debris markers with safety circles
        debris_colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']
        for i, dpos in enumerate(debris_positions):
            color = debris_colors[i % len(debris_colors)]
            ax.plot(
                dpos[0], dpos[1], 's', color=color, markersize=10,
                markeredgecolor='darkred', markeredgewidth=1.5, zorder=5
            )
            # Dashed safety circle
            circle = patches.Circle(
                dpos, self.safety_radius, linewidth=1,
                edgecolor='red', facecolor='none', linestyle='--', alpha=0.7
            )
            ax.add_patch(circle)
            # Inner collision circle
            inner_circle = patches.Circle(
                dpos, self.collision_radius, linewidth=1,
                edgecolor='darkred', facecolor='red', alpha=0.3
            )
            ax.add_patch(inner_circle)
            ax.annotate(
                f'D{i}', dpos,
                textcoords="offset points", xytext=(8, 8),
                fontsize=8, color='darkred', fontweight='bold'
            )

        # Spacecraft
        if spacecraft_position is not None:
            ax.plot(
                spacecraft_position[0], spacecraft_position[1], 'o',
                color='blue', markersize=14, markeredgecolor='darkblue',
                markeredgewidth=2, zorder=6
            )
            ax.annotate(
                'SC', spacecraft_position,
                textcoords="offset points", xytext=(-20, 10),
                fontsize=9, fontweight='bold', color='blue'
            )

        # Target
        if target_position is not None:
            ax.plot(
                target_position[0], target_position[1], '*',
                color='gold', markersize=20, markeredgecolor='orange',
                markeredgewidth=1.5, zorder=6
            )
            ax.annotate(
                'TARGET', target_position,
                textcoords="offset points", xytext=(10, 10),
                fontsize=10, fontweight='bold', color='orange'
            )

        ax.set_xlim(-0.5, self.world_size[0] + 0.5)
        ax.set_ylim(-0.5, self.world_size[1] + 0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('X Position', fontsize=12)
        ax.set_ylabel('Y Position', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.2, linestyle='--')

        plt.tight_layout()

        if filename is None:
            filename = "safety_heatmap.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath

    def plot_heatmap_comparison(
        self,
        debris_snapshots: List[Tuple[str, List[np.ndarray]]],
        spacecraft_position: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
        title: str = "Safety Heatmap Comparison",
        filename: Optional[str] = None,
        resolution: int = 50
    ) -> str:
        """
        Plot side-by-side heatmap comparison at different time snapshots.

        Args:
            debris_snapshots: List of (label, debris_positions) tuples
            spacecraft_position: Current spacecraft position
            target_position: Target position
            title: Plot title
            filename: Output filename
            resolution: Grid resolution per panel

        Returns:
            Path to saved comparison file
        """
        os.makedirs(self.output_dir, exist_ok=True)

        n_snapshots = len(debris_snapshots)
        if n_snapshots == 0:
            return ""

        fig, axes = plt.subplots(
            1, n_snapshots,
            figsize=(6 * n_snapshots, 5),
            dpi=self.dpi,
            squeeze=False
        )

        colors_cmap = ['#2ecc71', '#f1c40f', '#e74c3c']
        cmap = LinearSegmentedColormap.from_list('safety', colors_cmap, N=256)

        for idx, (label, debris_pos) in enumerate(debris_snapshots):
            ax = axes[0, idx]
            X, Y, risk_grid = self.compute_risk_grid_vectorized(
                debris_pos, resolution
            )

            im = ax.pcolormesh(X, Y, risk_grid, cmap=cmap, alpha=0.6,
                               shading='auto', vmin=0, vmax=1)

            for d_i, dpos in enumerate(debris_pos):
                ax.plot(dpos[0], dpos[1], 's', color='red', markersize=8,
                        markeredgecolor='darkred', markeredgewidth=1)
                circle = patches.Circle(
                    dpos, self.safety_radius, linewidth=0.8,
                    edgecolor='red', facecolor='none', linestyle='--', alpha=0.5
                )
                ax.add_patch(circle)

            if spacecraft_position is not None:
                ax.plot(spacecraft_position[0], spacecraft_position[1], 'o',
                        color='blue', markersize=10, markeredgecolor='darkblue',
                        markeredgewidth=1.5, zorder=6)

            if target_position is not None:
                ax.plot(target_position[0], target_position[1], '*',
                        color='gold', markersize=14, markeredgecolor='orange',
                        markeredgewidth=1, zorder=6)

            ax.set_xlim(-0.5, self.world_size[0] + 0.5)
            ax.set_ylim(-0.5, self.world_size[1] + 0.5)
            ax.set_aspect('equal')
            ax.set_title(label, fontsize=11, fontweight='bold')
            ax.set_xlabel('X', fontsize=10)
            ax.set_ylabel('Y', fontsize=10)
            ax.grid(True, alpha=0.15, linestyle='--')

        fig.colorbar(im, ax=axes[0, :].tolist(), label='Risk Score',
                     shrink=0.8, location='right')
        fig.suptitle(title, fontsize=14, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if filename is None:
            filename = "safety_heatmap_comparison.png"

        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)

        return filepath
