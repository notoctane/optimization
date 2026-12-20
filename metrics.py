from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np
import pandas as pd

from functions import FunctionWrapper
from optimizers import Optimizer


def fit_optimizers(
    optimizers: Sequence[type[Optimizer] | Optimizer],
    object_func: FunctionWrapper,
    hyperparams: Optional[dict[str, Any]] = None,
    per_optimizer_hyperparams: Optional[dict[str, dict[str, Any]]] = None,
) -> list[Optimizer]:
    """
    Запускает список оптимизаторов на одной целевой функции с едиными или индивидуальными
    гиперпараметрами и возвращает обученные экземпляры с заполненной историей.
    """
    base_params: dict[str, Any] = hyperparams.copy() if hyperparams else {}
    if "w" not in base_params:
        base_params["w"] = np.zeros(2, dtype=np.float64)

    trained_opts: list[Optimizer] = []
    per_opt = per_optimizer_hyperparams or {}

    for item in optimizers:
        if inspect.isclass(item):
            if not issubclass(item, Optimizer):
                raise TypeError(f"Ожидался подкласс Optimizer, получено: {item!r}")
            optimizer = item(object_func)
        elif isinstance(item, Optimizer):
            optimizer = item
        else:
            raise TypeError(f"Ожидался класс или экземпляр Optimizer, получено: {type(item)!r}")

        run_params = base_params.copy()
        opt_key = getattr(optimizer, "name", optimizer.__class__.__name__)
        if opt_key in per_opt:
            run_params.update(per_opt[opt_key])
        elif optimizer.__class__.__name__ in per_opt:
            run_params.update(per_opt[optimizer.__class__.__name__])

        for _ in optimizer.step(**run_params):
            pass

        trained_opts.append(optimizer)

    return trained_opts


def evaluate_optimizers(
    trained_optimizers: Sequence[Optimizer],
    task_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Формирует сводную таблицу метрик сравнения оптимизаторов для включения в научную статью:
    - Метод оптимизации
    - Число выполненных шагов/итераций
    - Статус сходимости (по норме градиента < epsilon)
    - Начальное и конечное значение целевой функции f(w_0), f(w_T)
    - Отклонение от известного глобального минимума |f(w_T) - f*| и ||w_T - w*||_2
    - Финальная норма градиента ||grad f(w_T)||_2
    - Время выполнения (мс)
    """
    rows: list[dict[str, Any]] = []

    for opt in trained_optimizers:
        if not opt.history_params:
            continue

        diff_f = opt.data.object_func
        resolved_task = task_name or getattr(diff_f, "name", "Task")
        w_final = opt.history_params[-1]
        f_init = float(opt.history_loss[0])
        f_final = float(opt.history_loss[-1])
        grad_final = float(opt.history_grad_norm[-1])

        loss_gap: Any = "N/A"
        dist_to_opt: Any = "N/A"
        if getattr(diff_f, "known_min_value", None) is not None:
            loss_gap = float(abs(f_final - diff_f.known_min_value))
        if getattr(diff_f, "known_min_point", None) is not None:
            dist_to_opt = float(np.linalg.norm(w_final - diff_f.known_min_point))

        constraint_viol: Any = "N/A"
        if hasattr(opt, "history_constraint_violation") and opt.history_constraint_violation:
            constraint_viol = float(opt.history_constraint_violation[-1])

        rows.append(
            {
                "Задача": resolved_task,
                "Метод": getattr(opt, "name", opt.__class__.__name__),
                "Итерации": opt.iterations_done,
                "Сходимость": "Да" if opt.converged else "Нет",
                "f(w_0)": round(f_init, 6),
                "f(w_T)": round(f_final, 8) if np.isfinite(f_final) else "Inf/NaN",
                "|f(w_T) - f*|": round(loss_gap, 8) if isinstance(loss_gap, float) else loss_gap,
                "||w_T - w*||_2": round(dist_to_opt, 6) if isinstance(dist_to_opt, float) else dist_to_opt,
                "||grad f(w_T)||_2": round(grad_final, 8) if np.isfinite(grad_final) else "Inf/NaN",
                "Невязка ограничений": round(constraint_viol, 8) if isinstance(constraint_viol, float) else constraint_viol,
                "Время (мс)": round(opt.elapsed_time * 1000.0, 3),
                "w_final": np.array2string(w_final, precision=4, separator=", "),
            }
        )

    return pd.DataFrame(rows)


def export_metrics_table(
    df: pd.DataFrame,
    output_dir: str | Path = "results",
    filename_prefix: str = "optimization_comparison",
) -> tuple[Path, Path]:
    """Сохраняет сводную таблицу метрик в CSV и Excel (.xlsx) для вставки в статью."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / f"{filename_prefix}.csv"
    xlsx_path = out_path / f"{filename_prefix}.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False)

    return csv_path, xlsx_path
