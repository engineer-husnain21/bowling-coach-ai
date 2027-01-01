import numpy as np
from numpy.typing import NDArray

from app.detectors.person_tracker import MAX_MISSED_FRAMES, BowlerChoice, PersonTracker

Box = tuple[float, float, float, float]


def find(choice: BowlerChoice, frames: list[list[Box]]) -> dict[int, int]:
    boxes: list[NDArray[np.float64]] = [
        np.array(frame, dtype=np.float64).reshape(-1, 4) for frame in frames
    ]
    return PersonTracker(choice).find_bowler(boxes)


def make_person(x: float, height: float = 100) -> Box:
    return (x, 0, x + 0.4 * height, height)


def test_find_bowler_when_umpire_is_there_first_picks_the_one_who_runs() -> None:
    umpire = make_person(300, height=200)
    frames = [[umpire]] * 3 + [[umpire, make_person(20 * i)] for i in range(10)]

    assert find(BowlerChoice.MOST_MOVEMENT, frames) == {position: 1 for position in range(3, 13)}


def test_find_bowler_when_bowler_enters_view_b_late_picks_the_largest() -> None:
    batter = make_person(300, height=60)
    frames = [[batter]] * 3 + [[batter, make_person(100, height=400 - 20 * i)] for i in range(5)]

    assert find(BowlerChoice.LARGEST, frames) == {position: 1 for position in range(3, 8)}


def test_find_bowler_when_bowler_is_hidden_does_not_jump_to_someone_else() -> None:
    frames = [[make_person(0)], [make_person(300)], [make_person(20), make_person(300)]]

    assert find(BowlerChoice.MOST_MOVEMENT, frames) == {0: 0, 2: 0}


def test_find_bowler_when_person_is_gone_for_long_starts_a_new_track() -> None:
    frames: list[list[Box]] = [[make_person(0)], *[[]] * MAX_MISSED_FRAMES, [make_person(10)]]

    assert len(find(BowlerChoice.MOST_MOVEMENT, frames)) == 1


def test_find_bowler_when_nobody_is_seen_returns_nothing() -> None:
    assert find(BowlerChoice.LARGEST, [[], []]) == {}
