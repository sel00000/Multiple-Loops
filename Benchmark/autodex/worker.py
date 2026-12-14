"""Importable simulation worker for Python spawn, including package entry points."""

import json

import numpy as np


def numpy_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported result type {type(value)}")


def execute(case):
    from assembly.autonomous import evaluate_table

    result = evaluate_table(
        case["prompt"],
        (case["part"],),
        "test",
        case["index"],
        layout=np.array(case["layout"]),
    )
    # The underlying contact scorer may return NumPy boolean scalars.
    result = json.loads(json.dumps(result, allow_nan=False, default=numpy_value))
    return {"case": case, "result": result}
