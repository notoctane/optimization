from __future__ import annotations

import io
import os
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from formula_parser import ALLOWED_FUNCTIONS, StringFunctionParser
from functions import (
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
from metrics import evaluate_optimizers, fit_optimizers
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


def _ensure_streamlit_runtime() -> None:
    """Позволяет запускать интерфейс даже через обычный `python3 app.py`."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is None and os.environ.get("STREAMLIT_BOOTSTRAPPED") != "1":
            env = os.environ.copy()
            env["STREAMLIT_BOOTSTRAPPED"] = "1"
            subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)], env=env, check=False)
            sys.exit(0)
    except Exception:
        pass


_ensure_streamlit_runtime()

st.set_page_config(
    page_title="Сравнение методов оптимизации",
    page_icon="📉",
    layout="wide",
)

st.title("Сравнение методов оптимизации для выпуклых и невыпуклых функций")
st.caption("Интерактивная исследовательская панель: конструктор формул из строки, визуализация траекторий и экспорт отчётов")


def parse_vector(raw: str, expected_dim: int | None = None) -> np.ndarray:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    arr = np.array([float(p) for p in parts], dtype=np.float64)
    if expected_dim is not None and len(arr) != expected_dim:
        raise ValueError(f"Ожидалась размерность {expected_dim}, получено {len(arr)}.")
    return arr


def parse_var_names(raw: str) -> list[str]:
    names = [v.strip() for v in raw.split(",") if v.strip()]
    if not names:
        raise ValueError("Укажите хотя бы одну переменную (например: x, y).")
    if len(set(names)) != len(names):
        raise ValueError("Имена переменных не должны повторяться.")
    for v in names:
        if not v.isidentifier():
            raise ValueError(f"Некорректное имя переменной: '{v}'.")
    return names


# =====================================================================
# БОКОВАЯ ПАНЕЛЬ НАСТРОЕК
# =====================================================================
st.sidebar.header("1. Целевая задача")

task_category = st.sidebar.selectbox(
    "Тип задачи",
    [
        "Конструктор своей функции из строки",
        "Готовые 2D-функции (выпуклые и невыпуклые)",
        "Многомерная функция (d > 2 + редукция размерности)",
        "Функция потерь регрессии (MSE / MAE)",
        "Условная оптимизация (метод множителей Лагранжа)",
    ],
)

dim = 2
cond_number = 25.0
custom_expr = "(x - 1)^2 + 5*(y - x^2)^2"
custom_vars_str = "x, y"
preset_name = ""
loss_type = "MSE"
n_samples = 120
noise_std = 0.25
constraint_expr = "x + y - 1"
w0_str = "-1.0, 1.5"
reduction_method = "pca"

if task_category == "Конструктор своей функции из строки":
    st.sidebar.info(
        "Поддерживается естественный ввод: `^` или `**` для степени, неявное умножение `2x`, `3(x+y)`, "
        f"функции: `{', '.join(sorted(ALLOWED_FUNCTIONS.keys()))}`, константы `pi`, `e`."
    )
    custom_vars_str = st.sidebar.text_input("Переменные (через запятую)", value="x, y")
    custom_expr = st.sidebar.text_input(
        "Формула целевой функции f(...)",
        value="(x - 1)^2 + 5*(y - x^2)^2 + 0.5*sin(3x)",
    )
    try:
        parsed_vars = parse_var_names(custom_vars_str)
        dim = len(parsed_vars)
    except Exception:
        dim = 2
    default_w0 = "-1.0, 1.5" if dim == 2 else ", ".join(["1.0"] * dim)
    w0_str = st.sidebar.text_input(f"Начальная точка w₀ ({dim} координат)", value=default_w0)
    if dim > 2:
        reduction_method = st.sidebar.selectbox("Метод редукции размерности для 2D-проекции", ["pca", "svd", "tsne"])

elif task_category == "Готовые 2D-функции (выпуклые и невыпуклые)":
    preset_name = st.sidebar.selectbox(
        "Выберите функцию",
        [
            "Квадратичная (выпуклая)",
            "Функция Матьяса (выпуклая)",
            "Функция Розенброка (невыпуклая, овражная)",
            "Функция Химмельблау (невыпуклая, мультимодальная)",
            "Функция Растригина (невыпуклая, локальные минимумы)",
            "Авторская из ноутбука: x² - y³ + x⁴",
        ],
    )
    if preset_name == "Квадратичная (выпуклая)":
        cond_number = st.sidebar.slider("Число обусловленности κ", 1.0, 100.0, 25.0, 1.0)
        w0_str = st.sidebar.text_input("Начальная точка w₀ (x, y)", value="4.0, -3.5")
    elif preset_name == "Функция Розенброка (невыпуклая, овражная)":
        w0_str = st.sidebar.text_input("Начальная точка w₀ (x, y)", value="-1.2, 1.0")
    elif preset_name == "Функция Химмельблау (невыпуклая, мультимодальная)":
        w0_str = st.sidebar.text_input("Начальная точка w₀ (x, y)", value="-0.5, -0.5")
    else:
        w0_str = st.sidebar.text_input("Начальная точка w₀ (x, y)", value="1.5, 1.5")

elif task_category == "Многомерная функция (d > 2 + редукция размерности)":
    preset_name = st.sidebar.selectbox(
        "Многомерная функция",
        ["Розенброк (d-мерный)", "Квадратичная (d-мерная)", "Растригин (d-мерный)"],
    )
    dim = st.sidebar.slider("Размерность пространства d", 3, 30, 10, 1)
    if preset_name == "Квадратичная (d-мерная)":
        cond_number = st.sidebar.slider("Число обусловленности κ", 1.0, 100.0, 20.0, 1.0)
    reduction_method = st.sidebar.selectbox("Метод редукции размерности для 2D-проекции", ["pca", "svd", "tsne"])
    w0_str = st.sidebar.text_input(
        f"Начальная точка w₀ ({dim} координат через запятую)",
        value=", ".join(["-0.5"] * dim),
    )

elif task_category == "Функция потерь регрессии (MSE / MAE)":
    loss_type = st.sidebar.radio("Функция потерь", ["MSE", "MAE"], horizontal=True)
    dim = st.sidebar.slider("Число признаков d", 2, 10, 4, 1)
    n_samples = st.sidebar.slider("Размер выборки N", 30, 500, 120, 10)
    noise_std = st.sidebar.slider("Уровень шума σ", 0.0, 1.0, 0.25, 0.05)
    w0_str = st.sidebar.text_input(
        f"Начальные веса w₀ ({dim} чисел)",
        value=", ".join(["0.0"] * dim),
    )

else:  # Условная оптимизация (Лагранж)
    custom_expr = st.sidebar.text_input("Целевая функция f(x, y)", value="x^2 + 2y^2")
    constraint_expr = st.sidebar.text_input("Ограничение равенства g(x, y) = 0", value="x + y - 1")
    w0_str = st.sidebar.text_input("Начальная точка w₀ (x, y)", value="2.5, -1.5")


st.sidebar.header("2. Выбор методов и гиперпараметры")

if task_category == "Условная оптимизация (метод множителей Лагранжа)":
    selected_methods = ["Lagrange Multipliers"]
    lr = st.sidebar.number_input("Шаг обучения (learning_rate)", min_value=1e-5, max_value=2.0, value=0.05, format="%.5f")
    rho = st.sidebar.number_input("Штрафной коэффициент ρ", min_value=0.1, max_value=100.0, value=4.0, step=0.5)
    inner_steps = st.sidebar.slider("Внутренних шагов градиента", 1, 50, 15, 1)
    epoches = st.sidebar.slider("Внешних итераций (эпох)", 10, 1000, 120, 10)
    epsilon = st.sidebar.number_input("Точность остановки ε", min_value=1e-9, max_value=1e-2, value=1e-6, format="%.1e")
else:
    available_methods = [
        "GD",
        "Momentum",
        "Nesterov Momentum",
        "RMSProp",
        "ADAM",
    ]
    if task_category == "Функция потерь регрессии (MSE / MAE)":
        available_methods.extend(["SGD", "Mini-Batch GD"])
    else:
        available_methods.append("Newton")

    default_selection = [m for m in available_methods if m in ("GD", "Momentum", "Nesterov Momentum", "RMSProp", "ADAM", "Newton", "Mini-Batch GD")]
    selected_methods = st.sidebar.multiselect("Алгоритмы для сравнения", available_methods, default=default_selection)

    lr = st.sidebar.number_input("Базовый шаг (learning_rate)", min_value=1e-5, max_value=2.0, value=0.01, format="%.5f")
    epoches = st.sidebar.slider("Максимум итераций / эпох", 10, 2000, 250, 10)
    epsilon = st.sidebar.number_input("Критерий остановки ||∇f|| < ε", min_value=1e-9, max_value=1e-2, value=1e-6, format="%.1e")

    with st.sidebar.expander("Параметры импульса, адаптивности и батчей"):
        gamma = st.slider("Momentum / ADAM β₁ (gamma)", 0.0, 0.999, 0.9, 0.01)
        betta = st.slider("RMSProp / ADAM β₂ (betta)", 0.5, 0.9999, 0.99, 0.001)
        batch_size = st.slider("Размер мини-батча (для LossFunction)", 1, 128, 20, 1)
        newton_lr = st.number_input("Шаг для метода Ньютона", min_value=0.01, max_value=2.0, value=1.0, step=0.05)
        newton_damping = st.number_input("Демпфирование Ньютона (λ)", min_value=1e-8, max_value=1.0, value=1e-3, format="%.1e")


run_clicked = st.sidebar.button("Запустить эксперимент", type="primary", width="stretch")

if run_clicked or "last_results" not in st.session_state:
    try:
        if task_category == "Конструктор своей функции из строки":
            var_names = parse_var_names(custom_vars_str)
            dim = len(var_names)
            w0 = parse_vector(w0_str, expected_dim=dim)
            parser = StringFunctionParser(variables=var_names)
            wrapper = parser.parse(custom_expr)
        else:
            w0 = parse_vector(w0_str, expected_dim=dim)

        if task_category == "Условная оптимизация (метод множителей Лагранжа)":
            parser_2d = StringFunctionParser(variables=["x", "y"])
            wrapper = parser_2d.parse(
                custom_expr,
                name=f"f(x, y) = {custom_expr} при {constraint_expr} = 0",
            )
            c_wrapper = parser_2d.parse(constraint_expr, name=f"{constraint_expr} = 0")
            opt = LagrangeMultipliers(wrapper, eq_constraints=[c_wrapper.object_func])
            for _ in opt.step(w=w0, learning_rate=lr, rho=rho, inner_steps=inner_steps, epoches=epoches, epsilon=epsilon):
                pass
            trained = [opt]

        else:
            if not selected_methods:
                st.warning("Выберите хотя бы один метод оптимизации в боковой панели.")
                st.stop()

            if task_category == "Готовые 2D-функции (выпуклые и невыпуклые)":
                if preset_name == "Квадратичная (выпуклая)":
                    wrapper = make_quadratic_function(dim=2, cond_number=cond_number)
                elif preset_name == "Функция Матьяса (выпуклая)":
                    wrapper = matyas_function()
                elif preset_name == "Функция Розенброка (невыпуклая, овражная)":
                    wrapper = rosenbrock_function(dim=2)
                elif preset_name == "Функция Химмельблау (невыпуклая, мультимодальная)":
                    wrapper = himmelblau_function()
                elif preset_name == "Функция Растригина (невыпуклая, локальные минимумы)":
                    wrapper = rastrigin_function(dim=2)
                else:
                    wrapper = custom_nonconvex_function()

            elif task_category == "Многомерная функция (d > 2 + редукция размерности)":
                if preset_name == "Розенброк (d-мерный)":
                    wrapper = rosenbrock_function(a=1.0, b=10.0, dim=dim)
                elif preset_name == "Квадратичная (d-мерная)":
                    wrapper = make_quadratic_function(dim=dim, cond_number=cond_number)
                else:
                    wrapper = rastrigin_function(dim=dim)

            elif task_category == "Функция потерь регрессии (MSE / MAE)":
                rng = np.random.default_rng(42)
                X = rng.normal(0.0, 1.0, size=(n_samples, dim))
                true_w = rng.uniform(-3.0, 3.0, size=dim)
                y = X @ true_w + rng.normal(0.0, noise_std, size=n_samples)
                wrapper = make_mse_loss(X, y) if loss_type == "MSE" else make_mae_loss(X, y)

            method_map = {
                "GD": GradientDescent,
                "SGD": StochasticGradientDescent,
                "Mini-Batch GD": MiniBatchGradientDescent,
                "Momentum": Momentum,
                "Nesterov Momentum": NesterovMomentum,
                "RMSProp": RMSProp,
                "ADAM": ADAM,
                "Newton": NewtonMethod,
            }
            opt_classes = [method_map[m] for m in selected_methods]

            is_loss = task_category == "Функция потерь регрессии (MSE / MAE)"
            per_opt = {
                "SGD": {"batch_size": 1},
                "Mini-Batch GD": {"batch_size": batch_size},
                "Momentum": {"gamma": gamma, "batch_size": batch_size if is_loss else None},
                "Nesterov Momentum": {"gamma": gamma, "batch_size": batch_size if is_loss else None},
                "RMSProp": {"betta": betta, "stop_epsilon": epsilon, "batch_size": batch_size if is_loss else None},
                "ADAM": {"gamma": gamma, "betta": betta, "stop_epsilon": epsilon, "batch_size": batch_size if is_loss else None},
                "Newton": {"learning_rate": newton_lr, "damping": newton_damping},
            }

            trained = fit_optimizers(
                opt_classes,
                wrapper,
                hyperparams={"w": w0, "learning_rate": lr, "epoches": epoches, "epsilon": epsilon},
                per_optimizer_hyperparams=per_opt,
            )

        df_metrics = evaluate_optimizers(trained)
        st.session_state["last_results"] = {
            "trained": trained,
            "wrapper": wrapper,
            "df": df_metrics,
            "category": task_category,
            "reduction": reduction_method,
        }

    except Exception as exc:
        st.error(f"Ошибка при разборе формулы или расчёте: {exc}")
        st.stop()


res = st.session_state["last_results"]
trained = res["trained"]
wrapper = res["wrapper"]
df_metrics = res["df"]

tab_plots, tab_3d, tab_table = st.tabs(["Графики сходимости и траектории", "Интерактивная 3D-поверхность", "Таблица метрик и экспорт"])

with tab_plots:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Динамика сходимости")
        log_scale = st.checkbox("Логарифмическая шкала осей Y", value=True)
        fig_conv = VisualizationGD.plot_convergence_curves(
            trained,
            title=f"Сходимость: {wrapper.object_func.name}",
            log_scale=log_scale,
        )
        st.pyplot(fig_conv, width="stretch")
        plt.close(fig_conv)

    with col2:
        if isinstance(wrapper, SimpleFunction) and len(trained[0].history_params[0]) == 2:
            st.subheader("2D-линии уровня и траектории")
            viz2d = VisualizationGD(wrapper)
            fig_cont = viz2d.plot_2d_contours(trained)
            st.pyplot(fig_cont, width="stretch")
            plt.close(fig_cont)
        else:
            st.subheader(f"Проекция многомерных траекторий ({res['reduction'].upper()})")
            fig_proj = VisualizationGD.plot_projected_trajectories(
                trained,
                method=res["reduction"],
                known_min_point=wrapper.object_func.known_min_point,
            )
            st.pyplot(fig_proj, width="stretch")
            plt.close(fig_proj)

with tab_3d:
    if isinstance(wrapper, SimpleFunction) and len(trained[0].history_params[0]) == 2:
        st.subheader("Интерактивная 3D-модель (Plotly)")
        limit_3d = st.slider("Радиус области отображения вокруг оптимума", 1.0, 10.0, 3.5, 0.5)
        viz3d = VisualizationGD(wrapper)
        viz3d.surface(limit=limit_3d, points=65)
        for idx, opt in enumerate(trained):
            viz3d.gradient_road(opt.history_params, name=opt.name, color=DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
        st.plotly_chart(viz3d.fig, width="stretch")
    else:
        st.info("3D-поверхность доступна для аналитических функций двух переменных (d = 2). Для d > 2 используйте 2D-проекцию (PCA / SVD / t-SNE) на первой вкладке.")

with tab_table:
    st.subheader("Сводные количественные показатели")
    st.dataframe(df_metrics, width="stretch")

    c_csv, c_xlsx = st.columns(2)
    with c_csv:
        csv_bytes = df_metrics.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "Скачать таблицу в CSV",
            data=csv_bytes,
            file_name="optimization_metrics.csv",
            mime="text/csv",
            width="stretch",
        )
    with c_xlsx:
        excel_buf = io.BytesIO()
        df_metrics.to_excel(excel_buf, index=False)
        st.download_button(
            "Скачать таблицу в Excel (.xlsx)",
            data=excel_buf.getvalue(),
            file_name="optimization_metrics.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
