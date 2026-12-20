from __future__ import annotations

import ast
import re
from typing import Any
import numpy as np
import tensorflow as tf

from functions import DifferentiableFunction, SimpleFunction


ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sin": tf.math.sin, 
    "cos": tf.math.cos,
    "tan": tf.math.tan,
    "asin": tf.math.asin,
    "acos": tf.math.acos,
    "atan": tf.math.atan,
    "sinh": tf.math.sinh,
    "cosh": tf.math.cosh,
    "tanh": tf.math.tanh,
    "exp": tf.math.exp,
    "log": tf.math.log,
    "ln": tf.math.log,
    "log10": lambda t: tf.math.log(t) / tf.math.log(tf.constant(10.0, dtype=tf.float64)),
    "sqrt": tf.math.sqrt,
    "abs": tf.math.abs,
    "sign": tf.math.sign,
    "floor": tf.math.floor,
    "ceil": tf.math.ceil,
}

ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": float(np.pi),
    "e": float(np.e),
}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def normalize_math_expression(expr: str) -> str:
    """
    Приводит человекочитаемую математическую запись к синтаксису Python:
    - заменяет '^' на '**' (x^2 -> x**2)
    - добавляет неявное умножение: '2x' -> '2*x', '2(x+1)' -> '2*(x+1)', '(x+1)(y-1)' -> '(x+1)*(y-1)', 'x sin(y)' -> 'x*sin(y)'
    - заменяет запятые в дробных числах (если нет вызовов с аргументами) не трогая списки
    """
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Пустая строка выражения.")

    # Замена степени ^ на **
    cleaned = cleaned.replace("^", "**")

    # Неявное умножение: число перед переменной или скобкой (2x -> 2*x, 3(x+1) -> 3*(x+1))
    cleaned = re.sub(r"(\d)\s*([a-zA-Z_(])", r"\1*\2", cleaned)

    # Неявное умножение: закрывающая скобка перед открывающей или переменной/числом
    cleaned = re.sub(r"\)\s*([a-zA-Z0-9_(])", r")*\1", cleaned)

    # Неявное умножение: переменная x, y, z, x0..x9 перед открывающей скобкой (но не имя функции sin(, cos( и т.д.)
    func_names_pattern = "|".join(sorted(ALLOWED_FUNCTIONS.keys(), key=len, reverse=True))
    cleaned = re.sub(
        rf"\b(?!(?:{func_names_pattern})\b)([a-zA-Z]\w*)\s*\(",
        r"\1*(",
        cleaned,
    )

    return cleaned


class StringFunctionParser:
    """
    Безопасный транслятор строкового математического выражения в дифференцируемую функцию
    (SimpleFunction) с автоматическим вычислением градиента и гессиана через TensorFlow.
    """

    def __init__(self, variables: list[str] | None = None) -> None:
        self.variables = variables or ["x", "y"]

    def validate_and_compile(self, expr_str: str) -> tuple[ast.Expression, str]:
        normalized = normalize_math_expression(expr_str)
        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Синтаксическая ошибка в формуле '{expr_str}': {exc.msg}") from exc

        allowed_names = set(self.variables) | set(ALLOWED_FUNCTIONS.keys()) | set(ALLOWED_CONSTANTS.keys())

        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST_NODES):
                raise ValueError(f"Запрещённая конструкция в формуле: {type(node).__name__}")

            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                    func_name = getattr(node.func, "id", str(node.func))
                    raise ValueError(
                        f"Неизвестная функция '{func_name}'. Доступны: {', '.join(sorted(ALLOWED_FUNCTIONS.keys()))}"
                    )
                if len(node.args) != 1 or node.keywords:
                    raise ValueError(f"Функция '{node.func.id}' принимает ровно 1 позиционный аргумент.")

            elif isinstance(node, ast.Name):
                if node.id not in allowed_names:
                    raise ValueError(
                        f"Неизвестная переменная '{node.id}'. Ожидаются переменные: {', '.join(self.variables)}"
                    )

        return tree, normalized

    def parse(
        self,
        expr_str: str,
        name: str | None = None,
        known_min_point: np.ndarray | None = None,
        known_min_value: float | None = None,
    ) -> SimpleFunction:
        """Создаёт готовый объект SimpleFunction из строки."""
        tree, normalized = self.validate_and_compile(expr_str)
        compiled_code = compile(tree, filename="<string_formula>", mode="eval")
        var_names = list(self.variables)

        def target_func(*args):
            if len(args) != len(var_names):
                raise ValueError(f"Ожидалось {len(var_names)} аргументов ({var_names}), получено {len(args)}.")

            local_ns: dict[str, Any] = dict(ALLOWED_FUNCTIONS)
            local_ns.update(ALLOWED_CONSTANTS)
            for v_name, v_val in zip(var_names, args):
                # Приводим к tf.Tensor float64, чтобы работали tf.math.sin/cos/exp даже на скалярах float
                if isinstance(v_val, (tf.Tensor, tf.Variable)):
                    local_ns[v_name] = tf.cast(v_val, tf.float64)
                else:
                    local_ns[v_name] = tf.constant(float(v_val), dtype=tf.float64)

            return eval(compiled_code, {"__builtins__": {}}, local_ns)

        diff_f = DifferentiableFunction(
            func=target_func,
            diff_variables=var_names,
            name=name or f"f({', '.join(var_names)}) = {expr_str}",
            known_min_point=known_min_point,
            known_min_value=known_min_value,
        )
        return SimpleFunction(diff_f)


def parse_function_from_string(
    expr_str: str,
    variables: list[str] | None = None,
    name: str | None = None,
) -> SimpleFunction:
    """Удобная функция-помощник для быстрого создания SimpleFunction из строки."""
    parser = StringFunctionParser(variables=variables)
    return parser.parse(expr_str, name=name)
