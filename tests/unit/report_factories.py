"""Builders for the analysis reports that the coach receives."""

from app.schemas.arm_action import ArmActionOutput, ElbowExtensionCheck
from app.schemas.ball import BallTrajectoryOutput
from app.schemas.ball_analysis import BallAnalysisReport
from app.schemas.ball_speed import BallSpeedOutput
from app.schemas.bowling_analysis import BowlingAnalysisReport
from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import NoBallOutput, NoBallVerdict
from app.schemas.pitch_map import BallLength, BallLine, BatterHand, PitchMapOutput
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from app.schemas.run_up import FrontFootLanding, RunUpOutput
from tests.unit.factories import make_video


def make_action_report(
    arm: BowlingArm = BowlingArm.RIGHT, is_measured: bool = True
) -> BowlingAnalysisReport:
    """Return a view A report. Without measurements, no delivery action was found."""
    metadata = make_video(fps=120).metadata
    if not is_measured:
        return BowlingAnalysisReport(
            metadata=metadata,
            arm=arm,
            release=ReleaseFrameOutput(frame_index=None),
            arm_action=ArmActionOutput(elbow_angles=[]),
            run_up=RunUpOutput(),
            no_ball=None,
        )
    return BowlingAnalysisReport(
        metadata=metadata,
        arm=arm,
        release=ReleaseFrameOutput(frame_index=200),
        arm_action=ArmActionOutput(
            elbow_angles=[],
            extension_check=ElbowExtensionCheck(
                horizontal_frame_index=188,
                release_frame_index=200,
                extension_degrees=8,
                limit_degrees=15,
                is_within_limit=True,
            ),
        ),
        run_up=RunUpOutput(
            steps_per_second=4,
            step_time_variation_percent=6,
            front_foot_landing=FrontFootLanding(
                frame_index=188, seconds_before_release=0.1, ankle=ImagePoint(x=0, y=0)
            ),
        ),
        no_ball=NoBallOutput(verdict=NoBallVerdict.LEGAL, ankle_past_crease_cm=-20, margin_cm=10),
    )


def make_ball_report(speed_kmh: float = 99, is_plausible: bool = True) -> BallAnalysisReport:
    return BallAnalysisReport(
        metadata=make_video(fps=120).metadata,
        arm=BowlingArm.RIGHT,
        release=ReleaseFrameOutput(frame_index=200),
        trajectory=BallTrajectoryOutput(),
        speed=BallSpeedOutput(average_speed_kmh=speed_kmh, is_plausible=is_plausible),
        pitch_map=PitchMapOutput(
            batter_hand=BatterHand.RIGHT,
            meters_from_batter_stumps=6.6,
            length=BallLength.GOOD,
            line=BallLine.OUTSIDE_OFF,
        ),
    )
