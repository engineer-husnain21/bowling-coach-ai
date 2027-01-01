# Bowling Coach AI

Analyzes a video of a cricket bowler and gives coaching feedback.

> **Status:** early development. The features below are planned; see [PLAN.md](PLAN.md) for what is done.

## Pipeline

Upload video → stabilize → pose and ball detection → metrics → AI coach feedback → voice → annotated video and report.

## Planned metrics

- Elbow angle and elbow extension between arm-horizontal and release
- Release frame
- Ball trajectory and bounce point
- Ball speed from release to bounce (km/h)
- Pitch map (line and length)
- Run-up rhythm and front-foot landing position

## Limitations

Elbow angles come from a single 2D side-on camera, so they are an approximation.
The comparison with the ICC 15° limit is coaching guidance only, never an official ICC verdict.
