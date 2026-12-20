from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Generator, Optional, Sequence
import numpy as np

from functions import DifferentiableFunction, FunctionWrapper, LossFunction


class Optimizer(ABC):
    """
    Базовый абстрактный класс для всех методов оптимизации.
    Обеспечивает единое логирование истории параметров, значений функции,
    нормы градиента, времени выполнения и остановку по критерию epsilon.
    """

    name: str = "Optimizer"

    def __init__(self, object_func: FunctionWrapper, hyperparams: Optional[dict] = None) -> None:
        self.data = object_func
        self.hyperparams: dict = hyperparams.copy() if hyperparams else {}
        self.history_params: list[np.ndarray] = []
        self.history_loss: list[float] = []
        self.history_grad_norm: list[float] = []
        self.elapsed_time: float = 0.0
        self.converged: bool = False
        self.iterations_done: int = 0

    def _reset_history(self, w0: np.ndarray) -> None:
        self.history_params = [w0.copy()]
        self.history_loss = [self.data.value(w0)]
        g0 = self.data.gradient(w0)
        self.history_grad_norm = [float(np.linalg.norm(g0))]
        self.elapsed_time = 0.0
        self.converged = False
        self.iterations_done = 0

    def _record_step(self, w: np.ndarray, grad: np.ndarray, epsilon: float) -> bool:
        """Сохраняет состояние и проверяет критерий остановки ||grad|| < epsilon или NaN."""
        self.history_params.append(w.copy())
        loss_val = self.data.value(w)
        grad_norm = float(np.linalg.norm(grad))
        self.history_loss.append(loss_val)
        self.history_grad_norm.append(grad_norm)
        self.iterations_done += 1

        if not np.isfinite(loss_val) or not np.all(np.isfinite(w)):
            self.converged = False
            return True

        if grad_norm < epsilon:
            self.converged = True
            return True

        return False

    def _iter_batches(self, batch_size: Optional[int], epoch: int) -> Generator:
        if isinstance(self.data, LossFunction):
            return self.data.batch_init(batch_size=batch_size, seed=epoch)
        return self.data.batch_init()

    @abstractmethod
    def step(self, w: np.ndarray, **kwargs) -> Generator[np.ndarray, None, None]:
        raise NotImplementedError


class GradientDescent(Optimizer):
    """Классический пакетный градиентный спуск (Full-Batch GD)."""

    name = "GD"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        epoches: int = 1000,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        self.hyperparams = {
            "learning_rate": learning_rate,
            "epoches": epoches,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for _ in range(epoches):
            grad = self.data.gradient(w, batch=None)
            w = w - learning_rate * grad
            stop = self._record_step(w, grad, epsilon)
            self.elapsed_time = time.perf_counter() - t0
            yield w
            if stop:
                break


class StochasticGradientDescent(Optimizer):
    """Стохастический градиентный спуск (SGD, batch_size=1 по умолчанию для LossFunction)."""

    name = "SGD"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        batch_size: int = 1,
        epoches: int = 1000,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                grad = self.data.gradient(w, batch=batch)
                w = w - learning_rate * grad
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break

class MiniBatchGradientDescent(Optimizer):
    """Мини-батч градиентный спуск (Mini-Batch GD)."""

    name = "Mini-Batch GD"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        batch_size: int = 16,
        epoches: int = 1000,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                grad = self.data.gradient(w, batch=batch)
                w = w - learning_rate * grad
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break


class Momentum(Optimizer):
    """
    Метод тяжёлого шара (Polyak Momentum):
    v_t = gamma * v_{t-1} - learning_rate * grad(w_t)
    w_{t+1} = w_t + v_t
    """

    name = "Momentum"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        gamma: float = 0.9,
        batch_size: Optional[int] = None,
        epoches: int = 1000,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        velocity = np.zeros_like(w, dtype=np.float64)
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                grad = self.data.gradient(w, batch=batch)
                velocity = gamma * velocity - learning_rate * grad
                w = w + velocity
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break


class NesterovMomentum(Optimizer):
    """
    Ускоренный градиент Нестерова (NAG):
    v_t = gamma * v_{t-1} - learning_rate * grad(w_t + gamma * v_{t-1})
    w_{t+1} = w_t + v_t
    """

    name = "Nesterov Momentum"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        gamma: float = 0.9,
        batch_size: Optional[int] = None,
        epoches: int = 1000,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        velocity = np.zeros_like(w, dtype=np.float64)
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                lookahead_w = w + gamma * velocity
                grad = self.data.gradient(lookahead_w, batch=batch)
                velocity = gamma * velocity - learning_rate * grad
                w = w + velocity
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break


class RMSProp(Optimizer):
    """
    Адаптивный градиентный метод RMSProp:
    W_t = betta * W_{t-1} + (1 - betta) * grad^2
    w_{t+1} = w_t - (learning_rate / sqrt(W_t + epsilon)) * grad
    """

    name = "RMSProp"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        betta: float = 0.9,
        batch_size: Optional[int] = None,
        epoches: int = 1000,
        epsilon: float = 1e-8,
        stop_epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        sq_grad_avg = np.zeros_like(w, dtype=np.float64)
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "betta": betta,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                grad = self.data.gradient(w, batch=batch)
                sq_grad_avg = betta * sq_grad_avg + (1.0 - betta) * (grad ** 2)
                lr_k = learning_rate / (np.sqrt(sq_grad_avg) + epsilon)
                w = w - lr_k * grad
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, stop_epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break


class ADAM(Optimizer):
    """
    Адаптивный метод моментов ADAM с коррекцией смещения (bias correction):
    m_t = beta1 * m_{t-1} + (1 - beta1) * grad
    v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
    m_hat = m_t / (1 - beta1^t), v_hat = v_t / (1 - beta2^t)
    w_{t+1} = w_t - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
    """

    name = "ADAM"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        gamma: float = 0.9,
        betta: float = 0.999,
        batch_size: Optional[int] = None,
        epoches: int = 1000,
        epsilon: float = 1e-8,
        stop_epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        m = np.zeros_like(w, dtype=np.float64)
        v = np.zeros_like(w, dtype=np.float64)
        self.hyperparams = {
            "batch_size": batch_size,
            "epoches": epoches,
            "learning_rate": learning_rate,
            "beta1 (gamma)": gamma,
            "beta2 (betta)": betta,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()
        t_step = 0

        for epoch in range(epoches):
            stop = False
            for batch in self._iter_batches(batch_size, epoch):
                t_step += 1
                grad = self.data.gradient(w, batch=batch)
                m = gamma * m + (1.0 - gamma) * grad
                v = betta * v + (1.0 - betta) * (grad ** 2)

                m_hat = m / (1.0 - (gamma ** t_step))
                v_hat = v / (1.0 - (betta ** t_step))

                w = w - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
                full_grad = self.data.gradient(w, batch=None) if batch is not None else grad
                stop = self._record_step(w, full_grad, stop_epsilon)
                self.elapsed_time = time.perf_counter() - t0
                yield w
                if stop:
                    break
            if stop:
                break


class NewtonMethod(Optimizer):
    """
    Метод Ньютона второго порядка с демпфированием Левинберга–Марквардта:
    w_{t+1} = w_t - alpha * (H(w_t) + damping * I)^{-1} * grad(w_t)
    Регуляризация обеспечивает устойчивость на невыпуклых функциях и вблизи седловых точек.
    """

    name = "Newton"

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 1.0,
        damping: float = 1e-4,
        epoches: int = 200,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        d = len(w)
        eye = np.eye(d, dtype=np.float64)
        self.hyperparams = {
            "learning_rate": learning_rate,
            "damping": damping,
            "epoches": epoches,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        t0 = time.perf_counter()

        for _ in range(epoches):
            grad = self.data.gradient(w, batch=None)
            hess = self.data.hessian(w, batch=None)

            reg = damping
            for _attempt in range(10):
                try:
                    direction = np.linalg.solve(hess + reg * eye, grad)
                    if np.dot(direction, grad) > 0:
                        break
                except np.linalg.LinAlgError:
                    pass
                reg *= 10.0
            else:
                direction = grad

            w = w - learning_rate * direction
            stop = self._record_step(w, grad, epsilon)
            self.elapsed_time = time.perf_counter() - t0
            yield w
            if stop:
                break


class LagrangeMultipliers(Optimizer):
    """
    Метод расширенного лагранжиана (Augmented Lagrangian / метод множителей Лагранжа)
    для условной минимизации f(w) при ограничениях равенства g_i(w) = 0:
    L_rho(w, lambda) = f(w) + sum(lambda_i * g_i(w)) + (rho / 2) * sum(g_i(w)^2)
    """

    name = "Lagrange Multipliers"

    def __init__(
        self,
        object_func: FunctionWrapper,
        eq_constraints: Optional[Sequence[DifferentiableFunction]] = None,
        hyperparams: Optional[dict] = None,
    ) -> None:
        super().__init__(object_func, hyperparams)
        self.eq_constraints: list[DifferentiableFunction] = list(eq_constraints) if eq_constraints else []
        self.multipliers: np.ndarray = np.zeros(len(self.eq_constraints), dtype=np.float64)
        self.history_constraint_violation: list[float] = []

    def _eval_constraints(self, w: np.ndarray) -> np.ndarray:
        if not self.eq_constraints:
            return np.zeros(0, dtype=np.float64)
        return np.array([c.eval_value(*w) for c in self.eq_constraints], dtype=np.float64)

    def _lagrangian_gradient(self, w: np.ndarray, lambdas: np.ndarray, rho: float) -> np.ndarray:
        grad_f = self.data.gradient(w, batch=None)
        if not self.eq_constraints:
            return grad_f

        total_grad = grad_f.copy()
        for lam, c_func in zip(lambdas, self.eq_constraints):
            g_val = c_func.eval_value(*w)
            grad_g = np.asarray(c_func.gradient(*w), dtype=np.float64)
            total_grad = total_grad + (lam + rho * g_val) * grad_g
        return total_grad

    def step(
        self,
        w: np.ndarray,
        learning_rate: float = 0.01,
        rho: float = 5.0,
        rho_growth: float = 1.05,
        inner_steps: int = 10,
        epoches: int = 200,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> Generator[np.ndarray, None, None]:
        w = np.asarray(w, dtype=np.float64).copy()
        m = len(self.eq_constraints)
        lambdas = np.zeros(m, dtype=np.float64)
        self.multipliers = lambdas

        self.hyperparams = {
            "learning_rate": learning_rate,
            "rho": rho,
            "inner_steps": inner_steps,
            "epoches": epoches,
            "epsilon": epsilon,
        }
        self._reset_history(w)
        c0 = self._eval_constraints(w)
        self.history_constraint_violation = [float(np.linalg.norm(c0))]
        t0 = time.perf_counter()

        for _ in range(epoches):
            for _inner in range(inner_steps):
                grad_l = self._lagrangian_gradient(w, lambdas, rho)
                w = w - learning_rate * grad_l

            c_vals = self._eval_constraints(w)
            lambdas = lambdas + rho * c_vals
            self.multipliers = lambdas.copy()
            rho = min(rho * rho_growth, 1e6)

            grad_l = self._lagrangian_gradient(w, lambdas, rho)
            violation = float(np.linalg.norm(c_vals))
            self.history_constraint_violation.append(violation)

            stop = self._record_step(w, grad_l, epsilon)
            self.elapsed_time = time.perf_counter() - t0
            yield w
            if stop and violation < epsilon:
                break
