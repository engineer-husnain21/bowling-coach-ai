from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

# Furthest a person may move between frames, as a fraction of their height in the image.
MAX_SHIFT_PER_FRAME = 0.25
MAX_MISSED_FRAMES = 30

Array = NDArray[np.float64]


class BowlerChoice(StrEnum):
    """How to tell the bowler from the other people in view."""

    # View A: the bowler runs across the image while the others stay near their place.
    MOST_MOVEMENT = "most_movement"
    # View B: the bowler runs past the camera and is closer to it than anyone else.
    LARGEST = "largest"


@dataclass
class _Track:
    """One person. `people` maps a position in the video to the person's row in that frame."""

    last_box: Array
    last_position: int
    people: dict[int, int] = field(default_factory=dict)
    centers: list[Array] = field(default_factory=list)
    largest_area: float = 0.0

    def add(self, position: int, person: int, box: Array) -> None:
        self.last_box, self.last_position = box, position
        self.people[position] = person
        self.centers.append(_get_center(box))
        self.largest_area = max(self.largest_area, float((box[2] - box[0]) * (box[3] - box[1])))

    def measure_movement(self) -> float:
        """Return the size of the area that the person moved through, in pixels."""
        return float(np.linalg.norm(np.ptp(np.array(self.centers), axis=0)))

    def get_shift(self, box: Array, position: int) -> float:
        """Return how far a box is from this person. Above 1 is too far to be the same person."""
        distance = float(np.linalg.norm(_get_center(box) - _get_center(self.last_box)))
        height = float(self.last_box[3] - self.last_box[1])
        return distance / (MAX_SHIFT_PER_FRAME * height * (position - self.last_position))


class PersonTracker:
    """Follows every person through the video, then picks the bowler."""

    def __init__(self, bowler_choice: BowlerChoice) -> None:
        self._bowler_choice = bowler_choice

    def find_bowler(self, boxes_per_frame: list[Array]) -> dict[int, int]:
        """Return the bowler's row in each frame where they were seen.

        Each item holds the person boxes (n, 4) of one frame as x1, y1, x2, y2.
        """
        tracks: list[_Track] = []
        for position, boxes in enumerate(boxes_per_frame):
            active = [
                track for track in tracks if position - track.last_position <= MAX_MISSED_FRAMES
            ]
            matches = self._match(active, boxes, position)
            for person, box in enumerate(boxes):
                track = matches.get(person)
                if track is None:
                    track = _Track(last_box=box, last_position=position)
                    tracks.append(track)
                track.add(position, person, box)
        if not tracks:
            return {}
        if self._bowler_choice is BowlerChoice.LARGEST:
            return max(tracks, key=lambda track: track.largest_area).people
        return max(tracks, key=lambda track: (track.measure_movement(), track.largest_area)).people

    @staticmethod
    def _match(tracks: list[_Track], boxes: Array, position: int) -> dict[int, _Track]:
        """Pair people with tracks, closest pairs first."""
        shifts = sorted(
            (track.get_shift(box, position), person, index)
            for index, track in enumerate(tracks)
            for person, box in enumerate(boxes)
        )
        matches: dict[int, _Track] = {}
        used: set[int] = set()
        for shift, person, index in shifts:
            if shift <= 1 and person not in matches and index not in used:
                matches[person] = tracks[index]
                used.add(index)
        return matches


def _get_center(box: Array) -> Array:
    return np.asarray((box[:2] + box[2:]) / 2, dtype=np.float64)
