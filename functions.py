from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Generator, Optional, Sequence
import numpy as np
import tensorflow as tf


@dataclass
class DifferentiableFunction:
    """
    Обёртка над дифференцируемой функцией с автоматическим вычислением
    градиента и матрицы Гессе через TensorFlow (float64) или пользовательские функции.
    """
    func: Callable
    diff_variables: list[str]
    gradient: Optional[Callable] = None
    hessian: Optional[Callable] = None
    name: str = "Function"
    known_min_point: Optional[np.ndarray] = None
    known_min_value: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.diff_variables, str):
            self.diff_variables = [self.diff_variables]

        if self.gradient is None:
            self.gradient = self._eval_gradient

        if self.hessian is None:
            self.hessian = self._eval_hessian

    def _to_tf_vars(self, args: Sequence) -> list[tf.Variable]:
        return [tf.Variable(np.asarray(arg, dtype=np.float64), dtype=tf.float64) for arg in args]

    def eval_value(self, *args) -> float:
        """Вычисляет скалярное значение функции в заданной точке."""
        res = self.func(*args)
        if isinstance(res, tf.Tensor):
            return float(res.numpy())
        return float(np.asarray(res))

    def _eval_gradient(self, *args) -> np.ndarray:
        """Автоматическое вычисление градиента первого порядка только по дифференцируемым переменным."""
        tf_vars = self._to_tf_vars(args)
        n_diff = len(self.diff_variables)
        watched_vars = tf_vars[:n_diff]

        with tf.GradientTape(watch_accessed_variables=False) as tape:
            for v in watched_vars:
                tape.watch(v)
            z = self.func(*tf_vars)

        grads = tape.gradient(z, watched_vars)
        if len(grads) == 1:
            g = grads[0]
            return np.zeros_like(args[0], dtype=np.float64) if g is None else np.asarray(g.numpy(), dtype=np.float64)

        return np.array(
            [0.0 if g is None else float(g.numpy()) for g in grads],
            dtype=np.float64,
        )

    def _eval_hessian(self, *args) -> np.ndarray:
        """Автоматическое вычисление матрицы Гессе второго порядка (d x d)."""
        tf_vars = self._to_tf_vars(args)
        n_diff = len(self.diff_variables)
        watched_vars = tf_vars[:n_diff]

        with tf.GradientTape(persistent=True, watch_accessed_variables=False) as outer_tape:
            for v in watched_vars:
                outer_tape.watch(v)
            with tf.GradientTape(watch_accessed_variables=False) as inner_tape:
                for v in watched_vars:
                    inner_tape.watch(v)
                z = self.func(*tf_vars)
            grads = inner_tape.gradient(z, watched_vars)

        if len(watched_vars) == 1 and watched_vars[0].ndim == 1:
            g = grads[0]
            if g is None:
                d = watched_vars[0].shape[0]
                return np.zeros((d, d), dtype=np.float64)
            hess = outer_tape.jacobian(g, watched_vars[0])
            del outer_tape
            return np.asarray(hess.numpy(), dtype=np.float64)

        d = len(watched_vars)
        hess_matrix = np.zeros((d, d), dtype=np.float64)
        for i in range(d):
            if grads[i] is None:
                continue
            row_grads = outer_tape.gradient(grads[i], watched_vars)
            for j in range(d):
                hess_matrix[i, j] = 0.0 if row_grads[j] is None else float(row_grads[j].numpy())

        del outer_tape
        return hess_matrix


class FunctionWrapper(ABC):
    """Абстрактный базовый интерфейс для унификации обычных функций и функций потерь."""

    def __init__(self, object_func: DifferentiableFunction) -> None:
        self.object_func = object_func

    @abstractmethod
    def batch_init(self, batch_size: Optional[int] = None, seed: Optional[int] = None) -> Generator:
        pass

    @abstractmethod
    def value(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> float:
        pass

    @abstractmethod
    def gradient(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        pass

    @abstractmethod
    def hessian(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        pass


class SimpleFunction(FunctionWrapper):
    """Обёртка для аналитических функций R^d -> R произвольной размерности d."""

    def __init__(self, object_func: DifferentiableFunction) -> None:
        super().__init__(object_func)

    def batch_init(self, batch_size: Optional[int] = None, seed: Optional[int] = None) -> Generator:
        yield None

    def value(self, w: np.ndarray, batch: Optional[tuple] = None) -> float:
        w_arr = np.asarray(w, dtype=np.float64)
        return self.object_func.eval_value(*w_arr)

    def gradient(self, w: np.ndarray, batch: Optional[tuple] = None) -> np.ndarray:
        w_arr = np.asarray(w, dtype=np.float64)
        return np.asarray(self.object_func.gradient(*w_arr), dtype=np.float64)

    def hessian(self, w: np.ndarray, batch: Optional[tuple] = None) -> np.ndarray:
        w_arr = np.asarray(w, dtype=np.float64)
        return np.asarray(self.object_func.hessian(*w_arr), dtype=np.float64)


class LossFunction(FunctionWrapper):
    """Обёртка для функций потерь машинного обучения L(w; X, y) с поддержкой мини-батчей."""

    def __init__(
        self,
        object_func: DifferentiableFunction,
        args: np.ndarray,
        y: np.ndarray,
        add_bias: bool = False,
    ) -> None:
        super().__init__(object_func)
        X = np.asarray(args, dtype=np.float64)
        if add_bias:
            X = np.hstack((X, np.ones((X.shape[0], 1), dtype=np.float64)))
        self.args = X
        self.y = np.asarray(y, dtype=np.float64)

    @property
    def n_samples(self) -> int:
        return self.args.shape[0]

    @property
    def n_features(self) -> int:
        return self.args.shape[1]

    def batch_init(
        self,
        batch_size: Optional[int] = 8,
        seed: Optional[int] = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        n = self.n_samples
        if batch_size is None or batch_size >= n:
            yield self.args, self.y
            return

        rng = np.random.default_rng(seed)
        ids = rng.permutation(n)
        for start_id in range(0, n, batch_size):
            batch_ids = ids[start_id : start_id + batch_size]
            yield self.args[batch_ids], self.y[batch_ids]

    def value(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> float:
        w_arr = np.asarray(w, dtype=np.float64)
        x_b, y_b = (self.args, self.y) if batch is None else batch
        return self.object_func.eval_value(w_arr, x_b, y_b)

    def gradient(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        w_arr = np.asarray(w, dtype=np.float64)
        x_b, y_b = (self.args, self.y) if batch is None else batch
        return np.asarray(self.object_func.gradient(w_arr, x_b, y_b), dtype=np.float64)

    def hessian(self, w: np.ndarray, batch: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        w_arr = np.asarray(w, dtype=np.float64)
        x_b, y_b = (self.args, self.y) if batch is None else batch
        return np.asarray(self.object_func.hessian(w_arr, x_b, y_b), dtype=np.float64)


# =====================================================================
# БИБЛИОТЕКА ТЕСТОВЫХ ФУНКЦИЙ ДЛЯ ЭКСПЕРИМЕНТОВ В СТАТЬЕ
# =====================================================================

def make_quadratic_function(dim: int = 2, cond_number: float = 10.0) -> SimpleFunction:
    """
    Строго выпуклая квадратичная функция f(x) = 0.5 * sum(lambda_i * x_i^2)
    с заданным числом обусловленности cond_number = lambda_max / lambda_min.
    """
    eigenvalues = np.linspace(1.0, cond_number, dim)

    def f(*x):
        return 0.5 * sum(lam * (xi ** 2) for lam, xi in zip(eigenvalues, x))

    var_names = [f"x{i}" for i in range(dim)]
    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=var_names,
        name=f"Quadratic (d={dim}, kappa={cond_number})",
        known_min_point=np.zeros(dim, dtype=np.float64),
        known_min_value=0.0,
    )
    return SimpleFunction(diff_f)


def matyas_function() -> SimpleFunction:
    """Выпуклая функция Матьяса: f(x, y) = 0.26*(x^2 + y^2) - 0.48*x*y, минимум в (0, 0)."""
    def f(x, y):
        return 0.26 * (x ** 2 + y ** 2) - 0.48 * x * y

    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=["x", "y"],
        name="Matyas (Convex)",
        known_min_point=np.array([0.0, 0.0]),
        known_min_value=0.0,
    )
    return SimpleFunction(diff_f)


def rosenbrock_function(a: float = 1.0, b: float = 100.0, dim: int = 2) -> SimpleFunction:
    """
    Невыпуклая функция Розенброка (овражного типа):
    f(x) = sum_{i=1}^{d-1} [b*(x_{i+1} - x_i^2)^2 + (a - x_i)^2], минимум в (1, ..., 1).
    """
    def f(*x):
        total = 0.0
        for i in range(len(x) - 1):
            total = total + b * ((x[i + 1] - x[i] ** 2) ** 2) + ((a - x[i]) ** 2)
        return total

    var_names = [f"x{i}" for i in range(dim)]
    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=var_names,
        name=f"Rosenbrock (Non-convex, d={dim})",
        known_min_point=np.ones(dim, dtype=np.float64),
        known_min_value=0.0,
    )
    return SimpleFunction(diff_f)


def himmelblau_function() -> SimpleFunction:
    """
    Невыпуклая функция Химмельблау с 4 глобальными минимумами (f* = 0) и седловыми точками:
    f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2.
    """
    def f(x, y):
        return (x ** 2 + y - 11.0) ** 2 + (x + y ** 2 - 7.0) ** 2

    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=["x", "y"],
        name="Himmelblau (Non-convex)",
        known_min_point=np.array([3.0, 2.0]),
        known_min_value=0.0,
    )
    return SimpleFunction(diff_f)


def rastrigin_function(dim: int = 2, A: float = 10.0) -> SimpleFunction:
    """
    Мультимодальная невыпуклая функция Растригина с большим числом локальных минимумов:
    f(x) = A*d + sum(x_i^2 - A*cos(2*pi*x_i)), глобальный минимум в (0, ..., 0).
    """
    def f(*x):
        total = A * len(x)
        for xi in x:
            total = total + (xi ** 2 - A * tf.math.cos(2.0 * np.pi * xi))
        return total

    var_names = [f"x{i}" for i in range(dim)]
    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=var_names,
        name=f"Rastrigin (Multimodal, d={dim})",
        known_min_point=np.zeros(dim, dtype=np.float64),
        known_min_value=0.0,
    )
    return SimpleFunction(diff_f)


def custom_nonconvex_function() -> SimpleFunction:
    """Авторская невыпуклая функция из исходного ноутбука: f(x, y) = x^2 - y^3 + x^4."""
    def f(x, y):
        return (x ** 2 - 2.0 * y ** 3) + y ** 3 + x ** 4

    diff_f = DifferentiableFunction(
        func=f,
        diff_variables=["x", "y"],
        name="Custom Non-convex (x^2 - y^3 + x^4)",
    )
    return SimpleFunction(diff_f)


# =====================================================================
# ФУНКЦИИ ПОТЕРЬ ДЛЯ ЗАДАЧ РЕГРЕССИИ (MSE / MAE)
# =====================================================================

def mse_tf(w: tf.Tensor, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    predictions = tf.linalg.matvec(x, w)
    return tf.reduce_mean(tf.square(y - predictions))


def mae_tf(w: tf.Tensor, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    predictions = tf.linalg.matvec(x, w)
    return tf.reduce_mean(tf.abs(y - predictions))


def make_mse_loss(X: np.ndarray, y: np.ndarray, add_bias: bool = False) -> LossFunction:
    diff_f = DifferentiableFunction(func=mse_tf, diff_variables=["w"], name="MSE Loss")
    return LossFunction(diff_f, X, y, add_bias=add_bias)


def make_mae_loss(X: np.ndarray, y: np.ndarray, add_bias: bool = False) -> LossFunction:
    diff_f = DifferentiableFunction(func=mae_tf, diff_variables=["w"], name="MAE Loss")
    return LossFunction(diff_f, X, y, add_bias=add_bias)
