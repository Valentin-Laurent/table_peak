"""Uses SigmaQuoridor's published 9x9 network (MIT licence) as an opponent.

https://github.com/bartolomeo3000/SigmaQuoridor, file ``docs/models_9x9/best.onnx``. Only the
network is used, inside our own search: positions and moves are translated between the two
projects' conventions. Needs ``onnxruntime``, which is not a dependency of this project.
"""

from __future__ import annotations

import numpy as np

from table_peak.agents import quoridor_search as qs

SIZE = 9
CELLS = SIZE * SIZE
UNREACHABLE = -30.0
# Column and row change of its eight pawn actions; a straight jump counts as one step.
STEPS = [(0, 1), (0, -1), (-1, 0), (1, 0), (-1, 1), (1, 1), (-1, -1), (1, -1)]


def translate_planes(planes: np.ndarray) -> np.ndarray:
    """Our encoding to its own. Both show the board from the player to move, walking up."""
    out = planes.copy()
    # We mark a wall once, at its anchor; it marks both segments.
    out[:, 2, :, 1:] += planes[:, 2, :, :-1]
    out[:, 3, 1:, :] += planes[:, 3, :-1, :]
    out[:, 4:6] = planes[:, 4:6] * 5 / 10
    steps = planes[:, 6:8] * (2 * SIZE)
    out[:, 6:8] = np.where(steps < 0, 1.0, steps / (CELLS - 1))
    return out


def translate_policy(planes: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Its 8 pawn directions and 128 walls to our 81 destinations and 128 walls."""
    out = np.full((len(logits), qs.num_actions(SIZE)), UNREACHABLE, dtype=np.float32)
    out[:, CELLS:] = logits[:, 8:]
    pawns = planes[:, 0].reshape(-1, CELLS).argmax(axis=1)
    for k, (cols, rows) in enumerate(STEPS):
        for reach in (1, 2) if k < 4 else (1,):
            col, row = pawns % SIZE + cols * reach, pawns // SIZE + rows * reach
            on_board = np.flatnonzero((col >= 0) & (col < SIZE) & (row >= 0) & (row < SIZE))
            out[on_board, (row * SIZE + col)[on_board]] = logits[on_board, k]
    return out


def sigma_evaluator(path: str, threads: int = 1) -> qs.Evaluator:
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def run(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The published file accepts one position at a time.
        answers = [
            session.run(["policy_logits", "value"], {"input": one[None]})
            for one in translate_planes(planes)
        ]
        logits = np.concatenate([a[0] for a in answers])
        value = np.concatenate([a[1].reshape(-1) for a in answers])
        return translate_policy(planes, logits), value

    return run
