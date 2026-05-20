"""
Animation Renderer for Neuro-Symbolic Spacecraft Navigation.

Generates animated GIF/MP4 of the mission playback showing:
- Spacecraft movement
- Dynamic debris motion
- Safety radius overlays
- Verifier intervention markers
- Step-by-step progression
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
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


class AnimationRenderer:
    """
    Animated mission playback renderer.

    Creates frame-by-frame animation of the spacecraft navigation
    mission with real-time debris movement and safety overlays.
    """

    def __init__(
        self,
        world_size: Tuple[float, float] = (10.0, 10.0),
        safety_radius: float = 1.5,
        target_position: np.ndarray = None,
        figure_size: Tuple[int, int] = (10, 8),
        dpi: int = 100,
        fps: int = 5,
        output_dir: str = "outputs/animations"
    ):
        self.world_size = world_size
        self.safety_radius = safety_radius
        self.target_position = target_position if target_position is not None else np.array([9.0, 9.0])
        self.figure_size = figure_size
        self.dpi = dpi
        self.fps = fps
        self.output_dir = output_dir

    def render_animation(
        self,
        spacecraft_positions: List[np.ndarray],
        spacecraft_velocities: Optional[List[np.ndarray]] = None,
        debris_history: Optional[List[List[np.ndarray]]] = None,
        intervention_steps: Optional[List[int]] = None,
        replan_steps: Optional[List[int]] = None,
        escape_steps: Optional[List[int]] = None,
        title: str = "Neuro-Symbolic Spacecraft Mission",
        filename: Optional[str] = None
    ) -> str:
        """
        Render animated mission playback.

        Args:
            spacecraft_positions: Spacecraft position at each step
            spacecraft_velocities: Spacecraft velocity at each step
            debris_history: Debris positions at each step
            intervention_steps: Steps where verifier intervened
            replan_steps: Steps where replanning occurred
            escape_steps: Steps where escape mode was active
            title: Animation title
            filename: Output filename

        Returns:
            Path to saved animation file
        """
        os.makedirs(self.output_dir, exist_ok=True)

        if intervention_steps is None:
            intervention_steps = []
        if replan_steps is None:
            replan_steps = []
        if escape_steps is None:
            escape_steps = []

        num_frames = len(spacecraft_positions)

        # Pre-convert to sets for O(1) lookup
        intervention_set = set(intervention_steps)
        replan_set = set(replan_steps)
        escape_set = set(escape_steps)

        # Set up figure
        fig, ax = plt.subplots(1, 1, figsize=self.figure_size, dpi=self.dpi)

        # Debris colors
        debris_colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

        def init():
            ax.clear()
            ax.set_xlim(-0.5, self.world_size[0] + 0.5)
            ax.set_ylim(-0.5, self.world_size[1] + 0.5)
            ax.set_aspect('equal')
            return []

        def update(frame):
            ax.clear()
            ax.set_xlim(-0.5, self.world_size[0] + 0.5)
            ax.set_ylim(-0.5, self.world_size[1] + 0.5)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2, linestyle='--')

            # World boundary
            rect = patches.Rectangle(
                (0, 0), self.world_size[0], self.world_size[1],
                linewidth=2, edgecolor='black', facecolor='lightyellow', alpha=0.3
            )
            ax.add_patch(rect)

            # Title with step info and status
            status = ""
            status_color = 'black'
            if frame in escape_set:
                status = " | ESCAPE MODE"
                status_color = 'red'
            elif frame in intervention_set:
                status = " | INTERVENTION"
                status_color = 'orange'
            elif frame in replan_set:
                status = " | REPLAN"
                status_color = '#cc8800'

            ax.set_title(
                f"{title} | Step {frame}/{num_frames - 1}{status}",
                fontsize=12, fontweight='bold', color=status_color
            )

            # Plot debris at current frame
            if debris_history and frame < len(debris_history):
                current_debris = debris_history[frame]
                for i, dpos in enumerate(current_debris):
                    color = debris_colors[i % len(debris_colors)]
                    ax.plot(dpos[0], dpos[1], 's', color=color, markersize=8)
                    circle = patches.Circle(
                        dpos, self.safety_radius,
                        linewidth=1, edgecolor=color,
                        facecolor=color, alpha=0.08
                    )
                    ax.add_patch(circle)

                    # Debris label
                    ax.annotate(
                        f'D{i}', dpos,
                        textcoords="offset points", xytext=(6, 6),
                        fontsize=7, color=color, alpha=0.8
                    )

            # Target
            ax.plot(
                self.target_position[0], self.target_position[1], '*',
                color='gold', markersize=18, markeredgecolor='orange',
                markeredgewidth=1.5, zorder=5
            )

            # Spacecraft trail (last 20 steps)
            trail_start = max(0, frame - 20)
            if frame > 0:
                trail = np.array(spacecraft_positions[trail_start:frame + 1])
                # Fading trail
                for t in range(1, len(trail)):
                    seg_alpha = 0.15 + 0.55 * (t / len(trail))
                    ax.plot(
                        trail[t - 1:t + 1, 0], trail[t - 1:t + 1, 1],
                        '-', color='steelblue', alpha=seg_alpha, linewidth=1.2
                    )

            # Current spacecraft position
            pos = spacecraft_positions[frame]
            if frame in escape_set:
                sc_color = 'red'
                edge_color = 'darkred'
            elif frame in intervention_set:
                sc_color = 'orange'
                edge_color = 'darkorange'
            else:
                sc_color = 'blue'
                edge_color = 'darkblue'

            ax.plot(
                pos[0], pos[1], 'o', color=sc_color, markersize=12,
                markeredgecolor=edge_color, markeredgewidth=2, zorder=5
            )

            # Velocity arrow
            if spacecraft_velocities and frame < len(spacecraft_velocities):
                vel = spacecraft_velocities[frame]
                speed = np.linalg.norm(vel)
                if speed > 0.05:
                    scale = min(0.5, speed * 0.3)
                    direction = vel / speed
                    ax.annotate(
                        '', xy=(pos[0] + direction[0] * scale,
                                pos[1] + direction[1] * scale),
                        xytext=(pos[0], pos[1]),
                        arrowprops=dict(
                            arrowstyle='->', color='cyan',
                            lw=2, alpha=0.7
                        )
                    )

            # Intervention marker overlay
            if frame in intervention_set:
                ax.plot(
                    pos[0], pos[1], 'x', color='red',
                    markersize=15, markeredgewidth=3, zorder=7
                )

            # Replan marker
            if frame in replan_set:
                ax.annotate(
                    'R', pos,
                    textcoords="offset points", xytext=(10, -10),
                    fontsize=9, fontweight='bold', color='orange',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='orange', alpha=0.8)
                )

            # Start label on first frame
            if frame == 0:
                ax.annotate(
                    'START', pos,
                    textcoords="offset points", xytext=(-30, -15),
                    fontsize=10, fontweight='bold', color='darkgreen'
                )

            # Reached target label on last frame
            if frame == num_frames - 1:
                dist_to_target = np.linalg.norm(
                    np.array(pos) - self.target_position
                )
                if dist_to_target < 1.0:
                    ax.annotate(
                        'REACHED', pos,
                        textcoords="offset points", xytext=(-15, 15),
                        fontsize=10, fontweight='bold', color='darkgreen'
                    )

            ax.set_xlabel('X Position', fontsize=10)
            ax.set_ylabel('Y Position', fontsize=10)

            return []

        anim = FuncAnimation(
            fig, update, frames=num_frames, init_func=init,
            interval=1000 // self.fps, blit=False, repeat=False
        )

        if filename is None:
            filename = "mission_animation.gif"

        filepath = os.path.join(self.output_dir, filename)

        anim.save(filepath, writer=PillowWriter(fps=self.fps), dpi=self.dpi)
        plt.close(fig)

        return filepath

    def render_animation_mp4(
        self,
        spacecraft_positions: List[np.ndarray],
        spacecraft_velocities: Optional[List[np.ndarray]] = None,
        debris_history: Optional[List[List[np.ndarray]]] = None,
        intervention_steps: Optional[List[int]] = None,
        replan_steps: Optional[List[int]] = None,
        escape_steps: Optional[List[int]] = None,
        title: str = "Neuro-Symbolic Spacecraft Mission",
        filename: Optional[str] = None,
        bitrate: int = 2000
    ) -> str:
        """
        Render animated mission playback as MP4 (requires ffmpeg).

        Falls back to GIF if ffmpeg is not available.

        Args:
            spacecraft_positions: Spacecraft position at each step
            spacecraft_velocities: Spacecraft velocity at each step
            debris_history: Debris positions at each step
            intervention_steps: Steps where verifier intervened
            replan_steps: Steps where replanning occurred
            escape_steps: Steps where escape mode was active
            title: Animation title
            filename: Output filename
            bitrate: Video bitrate in kbps

        Returns:
            Path to saved animation file
        """
        try:
            from matplotlib.animation import FFMpegWriter
        except ImportError:
            # Fallback to GIF
            return self.render_animation(
                spacecraft_positions=spacecraft_positions,
                spacecraft_velocities=spacecraft_velocities,
                debris_history=debris_history,
                intervention_steps=intervention_steps,
                replan_steps=replan_steps,
                escape_steps=escape_steps,
                title=title,
                filename=filename.replace('.mp4', '.gif') if filename else None
            )

        os.makedirs(self.output_dir, exist_ok=True)

        if intervention_steps is None:
            intervention_steps = []
        if replan_steps is None:
            replan_steps = []
        if escape_steps is None:
            escape_steps = []

        num_frames = len(spacecraft_positions)
        intervention_set = set(intervention_steps)
        replan_set = set(replan_steps)
        escape_set = set(escape_steps)

        fig, ax = plt.subplots(1, 1, figsize=self.figure_size, dpi=self.dpi)
        debris_colors = ['#ff6b6b', '#ee5a24', '#f0932b', '#eb4d4b', '#6ab04c']

        def init():
            ax.clear()
            ax.set_xlim(-0.5, self.world_size[0] + 0.5)
            ax.set_ylim(-0.5, self.world_size[1] + 0.5)
            ax.set_aspect('equal')
            return []

        def update(frame):
            ax.clear()
            ax.set_xlim(-0.5, self.world_size[0] + 0.5)
            ax.set_ylim(-0.5, self.world_size[1] + 0.5)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2, linestyle='--')

            rect = patches.Rectangle(
                (0, 0), self.world_size[0], self.world_size[1],
                linewidth=2, edgecolor='black', facecolor='lightyellow', alpha=0.3
            )
            ax.add_patch(rect)

            status = ""
            if frame in escape_set:
                status = " | ESCAPE"
            elif frame in intervention_set:
                status = " | INTERVENTION"

            ax.set_title(
                f"{title} | Step {frame}/{num_frames - 1}{status}",
                fontsize=12, fontweight='bold'
            )

            if debris_history and frame < len(debris_history):
                for i, dpos in enumerate(debris_history[frame]):
                    color = debris_colors[i % len(debris_colors)]
                    ax.plot(dpos[0], dpos[1], 's', color=color, markersize=8)
                    circle = patches.Circle(
                        dpos, self.safety_radius,
                        linewidth=1, edgecolor=color,
                        facecolor=color, alpha=0.08
                    )
                    ax.add_patch(circle)

            ax.plot(
                self.target_position[0], self.target_position[1], '*',
                color='gold', markersize=18, markeredgecolor='orange',
                markeredgewidth=1.5, zorder=5
            )

            trail_start = max(0, frame - 20)
            if frame > 0:
                trail = np.array(spacecraft_positions[trail_start:frame + 1])
                ax.plot(trail[:, 0], trail[:, 1], '-', color='steelblue',
                        alpha=0.4, linewidth=1.2)

            pos = spacecraft_positions[frame]
            sc_color = 'red' if frame in escape_set else (
                'orange' if frame in intervention_set else 'blue')
            ax.plot(
                pos[0], pos[1], 'o', color=sc_color, markersize=12,
                markeredgecolor='darkblue', markeredgewidth=2, zorder=5
            )

            if frame in intervention_set:
                ax.plot(pos[0], pos[1], 'x', color='red', markersize=15,
                        markeredgewidth=3, zorder=7)

            ax.set_xlabel('X Position', fontsize=10)
            ax.set_ylabel('Y Position', fontsize=10)
            return []

        anim = FuncAnimation(
            fig, update, frames=num_frames, init_func=init,
            interval=1000 // self.fps, blit=False, repeat=False
        )

        if filename is None:
            filename = "mission_animation.mp4"

        filepath = os.path.join(self.output_dir, filename)

        writer = FFMpegWriter(fps=self.fps, bitrate=bitrate)
        anim.save(filepath, writer=writer, dpi=self.dpi)
        plt.close(fig)

        return filepath
