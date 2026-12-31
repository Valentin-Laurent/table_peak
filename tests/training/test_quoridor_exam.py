import numpy as np

from table_peak.games.quoridor import fast
from table_peak.games.quoridor.solver import solve
from table_peak.training.quoridor_exam import (
    conversion,
    legal_actions,
    make_exam,
    perfect_player,
)


def test_perfect_player_passes_and_random_player_does_not() -> None:
    solution = solve(5, 1)
    rng = np.random.default_rng(0)
    perfect = perfect_player(solution, rng)
    exam = make_exam(solution, 100)
    assert exam.mistakes(perfect(exam.states)) == 0
    assert conversion(perfect, solution, 20, 100, seed=0) == 1

    def random_player(states: np.ndarray) -> np.ndarray:
        return np.array([rng.choice(legal_actions(s)) for s in states])

    assert exam.mistakes(random_player(exam.states)) > 0.2
    assert conversion(random_player, solution, 20, 100, seed=0) < 0.5
    assert (exam.states[:, fast.WINNER] < 0).all()
