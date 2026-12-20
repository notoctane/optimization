from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from dim_reduction import ReductionMethod, TrajectoryProjector
from functions import FunctionWrapper, SimpleFunction
from optimizers import Optimizer


DEFAULT_PALETTE = [
    "#1f77b4",  # синий
    "#d62728",  # красный
    "#2ca02c",  # зелёный
    "#ff7f0e",  # оранжевый
    "#9467bd",  # фиолетовый
    "#8c564b",  # коричневый
    "#e377c2",  # розовый
    "#17becf",  # бирюзовый
    "#bcbd22",  # оливковый
]


class VisualizationGD:
    """
    Модуль визуализации работы методов оптимизации для научной публикации:
    1. Интерактивная 3D-поверхность функции и траектории спуска (Plotly -> HTML).
    2. 2D-контурная карта (линии уровня) с траекториями оптимизаторов (Matplotlib -> PNG/PDF).
    3. Проекция многомерных траекторий (d > 2) через PCA / SVD / t-SNE (Matplotlib -> PNG).
    4. Графики сходимости: значение функции потерь f(w_t) и норма градиента ||grad f(w_t)|| по итерациям.
    """

    def __init__(self, optimize_func: FunctionWrapper) -> None:
        self.optimize_func = optimize_func
        self.fig = go.Figure()

    def _surface_points(
        self,
        center: Sequence[float],
        limit: float,
        points: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        cx, cy = float(center[0]), float(center[1])
        x_lin = np.linspace(cx - limit, cx + limit, points)
        y_lin = np.linspace(cy - limit, cy + limit, points)
        return np.meshgrid(x_lin, y_lin)

    def _eval_grid(self, x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
        """Безопасно вычисляет сетку значений функции (включая функции с tf.math)."""
        rows, cols = x_grid.shape
        z_grid = np.zeros((rows, cols), dtype=np.float64)
        for i in range(rows):
            for j in range(cols):
                z_grid[i, j] = self.optimize_func.value(np.array([x_grid[i, j], y_grid[i, j]], dtype=np.float64))
        return z_grid

    def surface(
        self,
        center: Optional[Sequence[float]] = None,
        limit: float = 3.0,
        points: int = 80,
        colorscale: str = "Viridis",
        opacity: float = 0.82,
    ) -> go.Figure:
        """Строит 3D-поверхность целевой функции двух переменных вокруг заданного центра."""
        if center is None:
            known = getattr(self.optimize_func.object_func, "known_min_point", None)
            center = known[:2] if (known is not None and len(known) >= 2) else [0.0, 0.0]

        limit = max(float(limit), 0.5)
        x_grid, y_grid = self._surface_points(center, limit, points)
        z_grid = self._eval_grid(x_grid, y_grid)

        self.fig.add_trace(
            go.Surface(
                x=x_grid,
                y=y_grid,
                z=z_grid,
                colorscale=colorscale,
                opacity=opacity,
                showscale=True,
                colorbar=dict(title="f(x, y)"),
            )
        )
        self.fig.update_layout(
            title=f"3D-поверхность и траектории оптимизации: {self.optimize_func.object_func.name}",
            scene=dict(xaxis_title="x₁", yaxis_title="x₂", zaxis_title="f(x₁, x₂)"),
            margin=dict(l=0, r=0, b=0, t=45),
        )
        return self.fig

    def _init_axes(self, weights: Sequence[np.ndarray]) -> tuple[list[float], list[float], list[float]]:
        x, y, z = [], [], []
        for w in weights:
            w_arr = np.asarray(w, dtype=np.float64)
            if not np.all(np.isfinite(w_arr[:2])):
                break
            x.append(float(w_arr[0]))
            y.append(float(w_arr[1]))
            z.append(self.optimize_func.value(w_arr))
        return x, y, z

    def gradient_road(
        self,
        weights: Sequence[np.ndarray],
        name: str = "Trajectory",
        color: str = "crimson",
        line_width: int = 5,
        marker_size: int = 3,
    ) -> go.Figure:
        """Добавляет 3D-траекторию оптимизации на поверхность Plotly."""
        x, y, z = self._init_axes(weights)
        if not x:
            return self.fig

        self.fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=line_width),
                marker=dict(size=marker_size),
            )
        )
        return self.fig

    def save_3d_html(self, filepath: str | Path) -> Path:
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.fig.write_html(str(out))
        return out

    def show(self) -> None:
        self.fig.show()

    def plot_2d_contours(
        self,
        optimizers: Sequence[Optimizer],
        save_path: Optional[str | Path] = None,
        x_bounds: Optional[tuple[float, float]] = None,
        y_bounds: Optional[tuple[float, float]] = None,
        grid_points: int = 120,
        levels: int = 35,
    ) -> plt.Figure:
        """Строит 2D-карту линий уровня с наложенными траекториями всех оптимизаторов."""
        if not isinstance(self.optimize_func, SimpleFunction):
            raise TypeError("2D контурный график поддерживается для SimpleFunction с d=2.")

        all_pts = []
        for opt in optimizers:
            for w in opt.history_params:
                if np.all(np.isfinite(w[:2])) and np.max(np.abs(w[:2])) < 1e4:
                    all_pts.append(w[:2])
        known = getattr(self.optimize_func.object_func, "known_min_point", None)
        if known is not None and len(known) >= 2:
            all_pts.append(known[:2])

        pts_arr = np.array(all_pts) if all_pts else np.zeros((1, 2))
        if x_bounds is None:
            margin_x = max(0.5, 0.25 * (np.max(pts_arr[:, 0]) - np.min(pts_arr[:, 0])))
            x_bounds = (float(np.min(pts_arr[:, 0]) - margin_x), float(np.max(pts_arr[:, 0]) + margin_x))
        if y_bounds is None:
            margin_y = max(0.5, 0.25 * (np.max(pts_arr[:, 1]) - np.min(pts_arr[:, 1])))
            y_bounds = (float(np.min(pts_arr[:, 1]) - margin_y), float(np.max(pts_arr[:, 1]) + margin_y))

        x_lin = np.linspace(x_bounds[0], x_bounds[1], grid_points)
        y_lin = np.linspace(y_bounds[0], y_bounds[1], grid_points)
        x_grid, y_grid = np.meshgrid(x_lin, y_lin)
        z_grid = self._eval_grid(x_grid, y_grid)

        fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
        z_min, z_max = float(np.nanmin(z_grid)), float(np.nanmax(z_grid))
        if z_max > z_min and z_min >= 0:
            contour_levels = np.geomspace(max(z_min, 1e-4), z_max, levels)
        else:
            contour_levels = levels

        cs = ax.contour(x_grid, y_grid, z_grid, levels=contour_levels, cmap="viridis", alpha=0.65, linewidths=0.9)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%.2g")

        for idx, opt in enumerate(optimizers):
            color = DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]
            valid_w = [w[:2] for w in opt.history_params if np.all(np.isfinite(w[:2])) and np.max(np.abs(w[:2])) < 1e4]
            if not valid_w:
                continue
            traj = np.array(valid_w)
            ax.plot(traj[:, 0], traj[:, 1], "-o", color=color, markersize=2.5, linewidth=1.6, label=opt.name)
            ax.scatter(traj[-1, 0], traj[-1, 1], color=color, s=45, zorder=5)

        if len(all_pts) > 0:
            ax.scatter(pts_arr[0, 0], pts_arr[0, 1], color="black", marker="s", s=60, zorder=6, label="Старт w₀")
        if known is not None and len(known) >= 2:
            ax.scatter(known[0], known[1], color="gold", edgecolor="black", marker="*", s=160, zorder=7, label="Минимум w*")

        ax.set_title(f"Траектории оптимизации на линиях уровня: {self.optimize_func.object_func.name}")
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300)
        return fig

    @staticmethod
    def plot_convergence_curves(
        optimizers: Sequence[Optimizer],
        title: str = "Сходимость методов оптимизации",
        save_path: Optional[str | Path] = None,
        log_scale: bool = True,
    ) -> plt.Figure:
        """Строит парный график: f(w_t) и ||grad f(w_t)||_2 по итерациям для статьи."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

        for idx, opt in enumerate(optimizers):
            color = DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]
            losses = np.asarray(opt.history_loss, dtype=np.float64)
            grads = np.asarray(opt.history_grad_norm, dtype=np.float64)

            valid_mask = np.isfinite(losses) & (np.abs(losses) < 1e12)
            steps = np.arange(len(losses))[valid_mask]
            ax1.plot(steps, losses[valid_mask], linewidth=1.8, color=color, label=opt.name)

            valid_g = np.isfinite(grads) & (grads < 1e12)
            steps_g = np.arange(len(grads))[valid_g]
            ax2.plot(steps_g, grads[valid_g], linewidth=1.8, color=color, label=opt.name)

        if log_scale:
            all_pos_loss = all(np.all(np.asarray(o.history_loss)[np.isfinite(o.history_loss)] > 0) for o in optimizers if o.history_loss)
            if all_pos_loss:
                ax1.set_yscale("log")
            ax2.set_yscale("log")

        ax1.set_title("Значение целевой функции f(wₜ)")
        ax1.set_xlabel("Итерация t")
        ax1.set_ylabel("f(wₜ)")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8.5)

        ax2.set_title("Норма градиента ||∇f(wₜ)||₂")
        ax2.set_xlabel("Итерация t")
        ax2.set_ylabel("||∇f(wₜ)||₂")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.5)

        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300)
        return fig

    @staticmethod
    def plot_projected_trajectories(
        optimizers: Sequence[Optimizer],
        method: ReductionMethod = "pca",
        known_min_point: Optional[np.ndarray] = None,
        title: Optional[str] = None,
        save_path: Optional[str | Path] = None,
    ) -> plt.Figure:
        """
        Визуализирует многомерные траектории (d > 2) в 2D проекции с помощью PCA, SVD или t-SNE.
        """
        trajs: dict[str, list[np.ndarray]] = {}
        for opt in optimizers:
            valid = [w for w in opt.history_params if np.all(np.isfinite(w)) and np.max(np.abs(w)) < 1e6]
            if valid:
                trajs[opt.name] = valid

        extras = {"Минимум w*": known_min_point} if known_min_point is not None else None
        projector = TrajectoryProjector(method=method, n_components=2)
        proj_trajs, proj_extras = projector.fit_transform_trajectories(trajs, extra_points=extras)

        fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=150)
        for idx, (name, coords) in enumerate(proj_trajs.items()):
            color = DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]
            ax.plot(coords[:, 0], coords[:, 1], "-o", markersize=2.5, linewidth=1.6, color=color, label=name)
            ax.scatter(coords[-1, 0], coords[-1, 1], color=color, s=45, zorder=5)

        first_traj = next(iter(proj_trajs.values()))
        ax.scatter(first_traj[0, 0], first_traj[0, 1], color="black", marker="s", s=65, zorder=6, label="Старт w₀")

        if "Минимум w*" in proj_extras:
            opt_pt = proj_extras["Минимум w*"]
            ax.scatter(opt_pt[0], opt_pt[1], color="gold", edgecolor="black", marker="*", s=170, zorder=7, label="Минимум w*")

        var_info = ""
        if projector.explained_variance_ratio_ is not None:
            ev = projector.explained_variance_ratio_ * 100.0
            var_info = f" (объяснённая дисперсия: {ev[0]:.1f}% + {ev[1]:.1f}%)"

        method_upper = method.upper()
        ax.set_title(title or f"2D-проекция многомерных траекторий ({method_upper}){var_info}")
        ax.set_xlabel(f"{method_upper} Компонента 1")
        ax.set_ylabel(f"{method_upper} Компонента 2")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300)
        return fig
