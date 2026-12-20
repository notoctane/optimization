from __future__ import annotations

from typing import Literal, Optional, Sequence
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE


ReductionMethod = Literal["pca", "svd", "tsne"]


class TrajectoryProjector:
    """
    Проецирует траектории оптимизации из многомерного пространства параметров R^d (d > 2)
    в 2D или 3D пространство для визуализации сходимости методов.

    Поддерживает:
    - PCA (метод главных компонент, по умолчанию) — сохраняет глобальную геометрию и дисперсию траекторий;
    - SVD (сингулярное разложение) — без предварительного центрирования, полезно при привязке к нулю;
    - t-SNE — нелинейное локальное вложение (с автоматической защитой perplexity на коротких траекториях).
    """

    def __init__(
        self,
        method: ReductionMethod = "pca",
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 15.0,
    ) -> None:
        method_lower = method.lower()
        if method_lower not in ("pca", "svd", "tsne"):
            raise ValueError(f"Неподдерживаемый метод редукции размерности: {method!r}. Доступны: 'pca', 'svd', 'tsne'.")
        if n_components not in (2, 3):
            raise ValueError("n_components должен быть равен 2 или 3 для визуализации.")

        self.method: ReductionMethod = method_lower  # type: ignore[assignment]
        self.n_components = n_components
        self.random_state = random_state
        self.perplexity = perplexity
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self._model = None

    def fit_transform_trajectories(
        self,
        trajectories: dict[str, Sequence[np.ndarray]],
        extra_points: Optional[dict[str, np.ndarray]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Совместно обучает проектор на объединённом наборе точек всех траекторий
        (чтобы все оптимизаторы находились в единой системе координат) и возвращает
        спроецированные траектории и контрольные точки (например, глобальный минимум).
        """
        names = list(trajectories.keys())
        lengths = [len(trajectories[name]) for name in names]
        if not names or sum(lengths) == 0:
            raise ValueError("Передан пустой словарь траекторий для проекции.")

        all_blocks = [np.asarray(trajectories[name], dtype=np.float64) for name in names]
        extra_names = list(extra_points.keys()) if extra_points else []
        if extra_points:
            for ename in extra_names:
                pt = np.asarray(extra_points[ename], dtype=np.float64).reshape(1, -1)
                all_blocks.append(pt)

        stacked = np.vstack(all_blocks)
        n_samples, n_features = stacked.shape

        if n_features <= self.n_components:
            # Если размерность уже <= целевой, дополняем нулями при необходимости без искажения
            if n_features < self.n_components:
                pad = np.zeros((n_samples, self.n_components - n_features), dtype=np.float64)
                projected = np.hstack([stacked, pad])
            else:
                projected = stacked.copy()
            self.explained_variance_ratio_ = np.ones(min(n_features, self.n_components), dtype=np.float64) / max(n_features, 1)
        else:
            projected = self._apply_reduction(stacked)

        projected_trajs: dict[str, np.ndarray] = {}
        cursor = 0
        for name, length in zip(names, lengths):
            projected_trajs[name] = projected[cursor : cursor + length]
            cursor += length

        projected_extras: dict[str, np.ndarray] = {}
        for ename in extra_names:
            projected_extras[ename] = projected[cursor]
            cursor += 1

        return projected_trajs, projected_extras

    def _apply_reduction(self, data: np.ndarray) -> np.ndarray:
        n_samples, n_features = data.shape

        if self.method == "pca":
            max_comp = min(self.n_components, n_samples, n_features)
            model = PCA(n_components=max_comp, random_state=self.random_state)
            res = model.fit_transform(data)
            self.explained_variance_ratio_ = model.explained_variance_ratio_
            self._model = model
            return self._pad_if_needed(res)

        if self.method == "svd":
            max_comp = min(self.n_components, n_features - 1) if n_features > 1 else 1
            model = TruncatedSVD(n_components=max_comp, random_state=self.random_state)
            res = model.fit_transform(data)
            self.explained_variance_ratio_ = model.explained_variance_ratio_
            self._model = model
            return self._pad_if_needed(res)

        # t-SNE: perplexity строго меньше числа точек n_samples
        if n_samples < 4:
            # Слишком мало точек для t-SNE — безопасный откат на PCA
            fallback = PCA(n_components=min(self.n_components, n_samples, n_features), random_state=self.random_state)
            res = fallback.fit_transform(data)
            self.explained_variance_ratio_ = fallback.explained_variance_ratio_
            return self._pad_if_needed(res)

        safe_perplexity = float(min(self.perplexity, max(2.0, (n_samples - 1) / 3.0)))
        model = TSNE(
            n_components=self.n_components,
            perplexity=safe_perplexity,
            random_state=self.random_state,
            init="pca",
            learning_rate="auto",
        )
        res = model.fit_transform(data)
        self.explained_variance_ratio_ = None
        self._model = model
        return res

    def _pad_if_needed(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] < self.n_components:
            pad = np.zeros((arr.shape[0], self.n_components - arr.shape[1]), dtype=np.float64)
            return np.hstack([arr, pad])
        return arr
