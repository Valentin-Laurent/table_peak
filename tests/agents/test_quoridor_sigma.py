import numpy as np

from table_peak.agents import quoridor_search as qs
from table_peak.agents import quoridor_sigma as sigma
from table_peak.games.quoridor import fast


def _encoded(actions: list[int]) -> tuple[np.ndarray, np.ndarray]:
    s = fast.new_games(1)[0]
    for action in actions:
        fast.apply(s, action)
    planes = np.empty((1, qs.PLANES, 9, 9), dtype=np.float32)
    qs.encode(s, planes[0])
    return s, planes


def test_walls_cover_both_segments_and_counts_are_scaled() -> None:
    _, planes = _encoded([81 + 8 * 2 + 3, 81 + 64 + 8 * 4 + 5])  # one wall each way, player 0 next
    out = sigma.translate_planes(planes)[0]
    assert np.argwhere(out[2]).tolist() == [[2, 3], [2, 4]]
    assert np.argwhere(out[3]).tolist() == [[4, 5], [5, 5]]
    assert np.allclose(out[4:6], 0.9)
    assert np.isclose(out[6, 0, 0], 8 / 80)


def test_every_legal_move_gets_its_own_logit() -> None:
    """Including straight and sideways jumps, for both players."""
    logits = np.arange(136, dtype=np.float32)[None]
    face_to_face = [13, 67, 22, 58, 31, 49, 40]
    behind_wall = [*face_to_face, 81 + 8 * 3 + 4]  # player 1 cannot jump straight over
    for actions in ([], face_to_face, behind_wall, [*behind_wall, 48]):
        s, planes = _encoded(actions)
        policy = sigma.translate_policy(planes, logits)[0]
        mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
        fast.legal_mask(s, mask)
        if s[fast.CURRENT]:
            policy = policy[qs.turn_actions(9)]
        found = policy[mask]
        assert (found > sigma.UNREACHABLE).all()
        assert len(np.unique(found)) == len(found)
