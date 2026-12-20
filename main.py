from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Безголовый рендеринг для стабильного сохранения графиков в файлы
import numpy as np
import pandas as pd

from functions import (
    DifferentiableFunction,
    SimpleFunction,
    custom_nonconvex_function,
    himmelblau_function,
    make_mae_loss,
    make_mse_loss,
    make_quadratic_function,
    matyas_function,
    rastrigin_function,
    rosenbrock_function,
)
from metrics import evaluate_optimizers, export_metrics_table, fit_optimizers
from optimizers import (
    ADAM,
    GradientDescent,
    LagrangeMultipliers,
    MiniBatchGradientDescent,
    Momentum,
    NesterovMomentum,
    NewtonMethod,
    RMSProp,
    StochasticGradientDescent,
)
from visualization import DEFAULT_PALETTE, VisualizationGD


RESULTS_DIR = Path("results")


def run_convex_experiment() -> pd.DataFrame:
    """Эксперимент 1: Сравнение методов на строго выпуклой плохо обусловленной квадратичной функции."""
    func = make_quadratic_function(dim=2, cond_number=25.0)
    w0 = np.array([4.0, -3.5], dtype=np.float64)

    methods = [
        GradientDescent,
        Momentum,
        NesterovMomentum,
        RMSProp,
        ADAM,
        NewtonMethod,
    ]
    per_opt = {
        "GD": {"learning_rate": 0.05},
        "Momentum": {"learning_rate": 0.03, "gamma": 0.85},
        "Nesterov Momentum": {"learning_rate": 0.03, "gamma": 0.85},
        "RMSProp": {"learning_rate": 0.15, "betta": 0.9},
        "ADAM": {"learning_rate": 0.25, "gamma": 0.9, "betta": 0.999},
        "Newton": {"learning_rate": 1.0, "damping": 1e-6},
    }

    trained = fit_optimizers(
        methods,
        func,
        hyperparams={"w": w0, "epoches": 150, "epsilon": 1e-6},
        per_optimizer_hyperparams=per_opt,
    )

    viz = VisualizationGD(func)
    viz.surface(center=[0.0, 0.0], limit=4.5, points=70)
    for idx, opt in enumerate(trained):
        viz.gradient_road(opt.history_params, name=opt.name, color=DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
    viz.save_3d_html(RESULTS_DIR / "exp1_convex_3d.html")
    viz.plot_2d_contours(trained, save_path=RESULTS_DIR / "exp1_convex_contours.png", x_bounds=(-4.5, 4.5), y_bounds=(-4.5, 4.5))
    viz.plot_convergence_curves(trained, title="Эксперимент 1: Выпуклая квадратичная функция (κ = 25)", save_path=RESULTS_DIR / "exp1_convex_convergence.png")

    return evaluate_optimizers(trained, task_name="Выпуклая квадратичная (κ=25)")


def run_nonconvex_rosenbrock_experiment() -> pd.DataFrame:
    """Эксперимент 2: Невыпуклая овражная функция Розенброка (d=2)."""
    func = rosenbrock_function(a=1.0, b=100.0, dim=2)
    w0 = np.array([-1.2, 1.0], dtype=np.float64)

    methods = [
        GradientDescent,
        Momentum,
        NesterovMomentum,
        RMSProp,
        ADAM,
        NewtonMethod,
    ]
    per_opt = {
        "GD": {"learning_rate": 0.0015},
        "Momentum": {"learning_rate": 0.001, "gamma": 0.9},
        "Nesterov Momentum": {"learning_rate": 0.001, "gamma": 0.9},
        "RMSProp": {"learning_rate": 0.01, "betta": 0.9},
        "ADAM": {"learning_rate": 0.05, "gamma": 0.9, "betta": 0.999},
        "Newton": {"learning_rate": 1.0, "damping": 1e-3},
    }

    trained = fit_optimizers(
        methods,
        func,
        hyperparams={"w": w0, "epoches": 600, "epsilon": 1e-5},
        per_optimizer_hyperparams=per_opt,
    )

    viz = VisualizationGD(func)
    viz.surface(center=[0.5, 0.5], limit=2.0, points=75)
    for idx, opt in enumerate(trained):
        viz.gradient_road(opt.history_params, name=opt.name, color=DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
    viz.save_3d_html(RESULTS_DIR / "exp2_rosenbrock_3d.html")
    viz.plot_2d_contours(trained, save_path=RESULTS_DIR / "exp2_rosenbrock_contours.png", x_bounds=(-1.6, 1.6), y_bounds=(-0.8, 2.2))
    viz.plot_convergence_curves(trained, title="Эксперимент 2: Невыпуклая функция Розенброка", save_path=RESULTS_DIR / "exp2_rosenbrock_convergence.png")

    return evaluate_optimizers(trained, task_name="Розенброк (невыпуклая, d=2)")


def run_nonconvex_multimodal_experiment() -> pd.DataFrame:
    """Эксперимент 3: Мультимодальная невыпуклая функция Химмельблау (седловые точки + 4 минимума)."""
    func = himmelblau_function()
    w0 = np.array([-0.5, -0.5], dtype=np.float64)

    methods = [
        GradientDescent,
        Momentum,
        NesterovMomentum,
        RMSProp,
        ADAM,
        NewtonMethod,
    ]
    per_opt = {
        "GD": {"learning_rate": 0.01},
        "Momentum": {"learning_rate": 0.008, "gamma": 0.85},
        "Nesterov Momentum": {"learning_rate": 0.008, "gamma": 0.85},
        "RMSProp": {"learning_rate": 0.08, "betta": 0.9},
        "ADAM": {"learning_rate": 0.15, "gamma": 0.9, "betta": 0.999},
        "Newton": {"learning_rate": 1.0, "damping": 1e-2},
    }

    trained = fit_optimizers(
        methods,
        func,
        hyperparams={"w": w0, "epoches": 200, "epsilon": 1e-6},
        per_optimizer_hyperparams=per_opt,
    )

    viz = VisualizationGD(func)
    viz.plot_2d_contours(trained, save_path=RESULTS_DIR / "exp3_himmelblau_contours.png", x_bounds=(-4.5, 4.5), y_bounds=(-4.5, 4.5))
    viz.plot_convergence_curves(trained, title="Эксперимент 3: Функция Химмельблау (старт вблизи максимума)", save_path=RESULTS_DIR / "exp3_himmelblau_convergence.png")

    return evaluate_optimizers(trained, task_name="Химмельблау (мультимодальная)")


def run_regression_losses_experiment() -> pd.DataFrame:
    """Эксперимент 4: Сравнение GD, SGD, Mini-Batch GD, Momentum, NAG, RMSProp, ADAM на MSE и MAE."""
    rng = np.random.default_rng(42)
    n_samples, n_features = 120, 4
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    true_w = np.array([2.5, -1.8, 0.7, 3.2], dtype=np.float64)
    y = X @ true_w + rng.normal(0.0, 0.25, size=n_samples)
    w0 = np.zeros(n_features, dtype=np.float64)

    all_dfs: list[pd.DataFrame] = []
    for loss_label, loss_fn in [("MSE Loss", make_mse_loss(X, y)), ("MAE Loss", make_mae_loss(X, y))]:
        methods = [
            GradientDescent,
            StochasticGradientDescent,
            MiniBatchGradientDescent,
            Momentum,
            NesterovMomentum,
            RMSProp,
            ADAM,
        ]
        per_opt = {
            "GD": {"learning_rate": 0.08, "epoches": 80},
            "SGD": {"learning_rate": 0.01, "batch_size": 1, "epoches": 15},
            "Mini-Batch GD": {"learning_rate": 0.05, "batch_size": 20, "epoches": 40},
            "Momentum": {"learning_rate": 0.04, "gamma": 0.85, "batch_size": 20, "epoches": 40},
            "Nesterov Momentum": {"learning_rate": 0.04, "gamma": 0.85, "batch_size": 20, "epoches": 40},
            "RMSProp": {"learning_rate": 0.05, "betta": 0.9, "batch_size": 20, "epoches": 40},
            "ADAM": {"learning_rate": 0.08, "gamma": 0.9, "betta": 0.999, "batch_size": 20, "epoches": 40},
        }
        trained = fit_optimizers(
            methods,
            loss_fn,
            hyperparams={"w": w0, "epsilon": 1e-5},
            per_optimizer_hyperparams=per_opt,
        )
        slug = "mse" if "MSE" in loss_label else "mae"
        VisualizationGD.plot_convergence_curves(
            trained,
            title=f"Эксперимент 4: Обучение линейной регрессии ({loss_label})",
            save_path=RESULTS_DIR / f"exp4_{slug}_convergence.png",
        )
        all_dfs.append(evaluate_optimizers(trained, task_name=f"Регрессия ({loss_label}, d=4)"))

    return pd.concat(all_dfs, ignore_index=True)


def run_lagrange_experiment() -> pd.DataFrame:
    """
    Эксперимент 5: Условная минимизация методом множителей Лагранжа (Augmented Lagrangian).
    Задача: минимизировать f(x, y) = x^2 + 2*y^2 при условии x + y - 1 = 0.
    Аналитическое решение: x* = 2/3, y* = 1/3, f* = 2/3, lambda* = -4/3.
    """
    obj_f = DifferentiableFunction(
        func=lambda x, y: x ** 2 + 2.0 * (y ** 2),
        diff_variables=["x", "y"],
        name="Условная минимизация (x² + 2y², x + y = 1)",
        known_min_point=np.array([2.0 / 3.0, 1.0 / 3.0]),
        known_min_value=2.0 / 3.0,
    )
    wrapper = SimpleFunction(obj_f)
    constraint = DifferentiableFunction(func=lambda x, y: x + y - 1.0, diff_variables=["x", "y"], name="x + y - 1 = 0")

    lagrange_opt = LagrangeMultipliers(wrapper, eq_constraints=[constraint])
    w0 = np.array([2.5, -1.5], dtype=np.float64)
    for _ in lagrange_opt.step(w=w0, learning_rate=0.05, rho=4.0, inner_steps=15, epoches=120, epsilon=1e-6):
        pass

    viz = VisualizationGD(wrapper)
    viz.plot_2d_contours([lagrange_opt], save_path=RESULTS_DIR / "exp5_lagrange_contours.png", x_bounds=(-1.0, 3.0), y_bounds=(-2.0, 2.0))
    return evaluate_optimizers([lagrange_opt], task_name="Условная оптимизация (Лагранж)")


def run_high_dim_reduction_experiment() -> pd.DataFrame:
    """
    Эксперимент 6: Многомерная оптимизация (d=10) на функции Розенброка
    и визуализация траекторий с помощью редукции размерности (PCA, SVD, t-SNE).
    """
    dim = 10
    func = rosenbrock_function(a=1.0, b=10.0, dim=dim)
    w0 = np.full(dim, -0.5, dtype=np.float64)

    methods = [GradientDescent, Momentum, NesterovMomentum, RMSProp, ADAM]
    per_opt = {
        "GD": {"learning_rate": 0.004},
        "Momentum": {"learning_rate": 0.003, "gamma": 0.9},
        "Nesterov Momentum": {"learning_rate": 0.003, "gamma": 0.9},
        "RMSProp": {"learning_rate": 0.02, "betta": 0.9},
        "ADAM": {"learning_rate": 0.05, "gamma": 0.9, "betta": 0.999},
    }

    trained = fit_optimizers(
        methods,
        func,
        hyperparams={"w": w0, "epoches": 350, "epsilon": 1e-5},
        per_optimizer_hyperparams=per_opt,
    )

    for method in ("pca", "svd", "tsne"):
        VisualizationGD.plot_projected_trajectories(
            trained,
            method=method,  # type: ignore[arg-type]
            known_min_point=func.object_func.known_min_point,
            save_path=RESULTS_DIR / f"exp6_rosenbrock_d10_{method}.png",
        )

    return evaluate_optimizers(trained, task_name=f"Розенброк (d={dim}, редукция размерности)")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Запуск вычислительных экспериментов для научной статьи...")

    tables = [
        run_convex_experiment(),
        run_nonconvex_rosenbrock_experiment(),
        run_nonconvex_multimodal_experiment(),
        run_regression_losses_experiment(),
        run_lagrange_experiment(),
        run_high_dim_reduction_experiment(),
    ]

    full_report = pd.concat(tables, ignore_index=True)
    csv_path, xlsx_path = export_metrics_table(full_report, output_dir=RESULTS_DIR, filename_prefix="full_experiments_report")

    print("\n=== СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ===")
    print(full_report.to_string(index=False))
    print(f"\nГотово! Таблицы сохранены в:\n - {csv_path}\n - {xlsx_path}")
    print(f"Графики (PNG 300 dpi и 3D HTML) сохранены в папку: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
