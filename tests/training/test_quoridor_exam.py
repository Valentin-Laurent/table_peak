import numpy as np

from table_peak.games.quoridor import fast
from table_peak.games.quoridor.solver import solve
from table_peak.training.quoridor_exam import (
    conversion,
    legal_actions,
    make_exam,
    make_late_exam,
    match,
    perfect_player,
    search_player,
    shortest_path_player,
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


def test_late_exam_agrees_with_the_whole_game() -> None:
    exam = make_late_exam(5, 2, boards=3, per_board=10)
    perfect = perfect_player(solve(5, 2), np.random.default_rng(0))
    assert exam.mistakes(perfect(exam.states)) == 0


def test_shortest_path_player_beats_random_moves() -> None:
    rng = np.random.default_rng(0)

    def random_player(states: np.ndarray) -> np.ndarray:
        return np.array([rng.choice(legal_actions(s)) for s in states])

    bot = shortest_path_player(rng)
    assert match(bot, random_player, 5, 2, pairs=20, max_plies=100) > 0.9
    assert match(random_player, bot, 5, 2, pairs=20, max_plies=100) < 0.1


def test_search_bot_beats_the_shortest_path_bot() -> None:
    bot = shortest_path_player(np.random.default_rng(0))
    assert match(search_player(200, 100), bot, 5, 2, pairs=20, max_plies=100) > 0.6
