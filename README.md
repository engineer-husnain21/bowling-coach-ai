# Bowling Coach AI

Analyzes a video of a cricket bowler and gives coaching feedback.

> **Status:** early development. Pose detection and arm action work on local videos. See [PLAN.md](PLAN.md) for what is done and what comes next.

## Pipeline

Upload video → stabilize → pose and ball detection → metrics → AI coach feedback → voice → annotated video and report.

## Phase 1: pose and arm action

![Skeleton overlay on a synthetic bowling action](docs/images/skeleton_overlay_synthetic.gif)

*This demo uses synthetic keypoints, not real footage. The overlay, release frame and elbow angles are produced by the project's own code.*

What works now:

- Camera shake removal for handheld videos
- Body pose detection with YOLO, following one person through the clip
- Keypoint smoothing: uncertain points are dropped, short gaps are filled and jitter is reduced
- Elbow angle in every frame
- Estimated release frame
- Run-up rhythm, front foot landing and a no-ball check
- Estimated elbow extension from arm-horizontal to release, compared with the 15° limit

**Results on real bowling videos are not available yet.** The metrics are tested with fake keypoints only, so their accuracy on real footage has not been measured.

### Run it

You need [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python scripts/run_phase1.py path/to/video.mp4 --arm right
```

Use `--arm left` for a left-arm bowler and `--output-dir` to change where results go. The first run downloads the pose model (about 20 MB).

Two files are saved in `outputs/`:

- `<video name>_annotated.mp4`: the stabilized video with the overlay
- `<video name>_report.json`: all measurements

Settings such as the model and the maximum video length are listed in [.env.example](.env.example). Copy it to `.env` to change them.

### Slow-motion videos

Phones often save 120 or 240 fps recordings as a 30 fps file, which makes every time and speed wrong. Give the real capture rate to correct this:

```
uv run python scripts/run_phase1.py path/to/video.mp4 --capture-fps 240
```

You can also set `CAPTURE_FPS` in `.env`. The flag wins over the setting. The script shows the file's fps and the fps it used before it reads the frames.

`.env.example` sets `CAPTURE_FPS=120`. If you copy it to `.env`, every video is treated as 120 fps, so pass `--capture-fps 30` for a normal 30 fps video or leave the setting empty.

The default limit is 900 frames: 7.5 seconds at 120 fps, or 3.75 seconds at 240 fps. Raise `MAX_FRAME_COUNT` for longer clips if you have enough memory.

### Two camera views

| View | Where to stand | Used for |
|---|---|---|
| A | Side-on, level with the bowling crease, at 90° to the pitch | Elbow, release, run-up and no-ball |
| B | Behind the bowler's stumps, slightly raised, with the whole pitch and both sets of stumps in view | Ball speed and pitch map (coming next) |

View B needs the pitch corners marked once per video:

```
uv run python scripts/pick_pitch_corners.py path/to/view_b.mp4
```

Click the four points where the edges of the pitch meet the line of the stumps, in the order shown. Crosses then appear where the stumps should be. Save only if they sit on the real stumps. 

For the no-ball check, mark two points on the popping crease in the view A video:

```
uv run python scripts/pick_popping_crease.py path/to/view_a.mp4
```

Click the edge of the line nearer the bowler's stumps, because that edge decides a no-ball.

Keep the camera completely still while recording, because points are marked on the first frame only. After that, `run_phase1.py` finds the saved points by itself. Give the bowler's height with `--bowler-height 182` or `BOWLER_HEIGHT_CM`.

### Filming tips

- For view A, film side-on, with the whole bowler in view from run-up to follow-through.
- Use 60 fps or more, ideally 120 or 240. At 30 fps, the arm goes from horizontal to release in only a few frames, so smoothing has little to work with.
- Trim the clip to one delivery. The default limit is 900 frames.
- Other people may be in view. The app follows the person who moves the most in view A, and the person who appears largest in view B.

## Planned metrics

- Ball trajectory and bounce point
- Ball speed from release to bounce (km/h)
- Pitch map (line and length)

## Limitations

- Elbow angles come from a single 2D side-on camera, so they are an approximation. The comparison with the ICC 15° limit is coaching guidance only, never an official ICC verdict.
- Small errors in the detected joints can still change the elbow extension by several degrees after smoothing, most of all in low frame rate videos.
- The no-ball check uses the ankle, not the heel, so it answers "too close to call" within a margin (10 cm by default, `NO_BALL_MARGIN_CM`). It is not an umpiring decision. Set `BOWLER_HEIGHT_CM` for each bowler.
- The release frame is estimated from the bowling arm, not from the ball.
