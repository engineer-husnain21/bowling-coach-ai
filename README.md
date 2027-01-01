# Bowling Coach AI

Analyzes a video of a cricket bowler and gives coaching feedback.

> **Status:** early development. Arm action, run-up, no-ball, average speed (release to bounce) and pitch map run on local videos, but have not been checked on real bowling footage yet. See [PLAN.md](PLAN.md) for what is done and what comes next.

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
| B | Behind the bowler's stumps, slightly raised, with the whole pitch and both sets of stumps in view | Average speed (release to bounce) and pitch map |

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

## Phase 3: average speed (release to bounce) and pitch map

![Ball path, bounce and average speed on a synthetic delivery](docs/images/ball_trajectory_synthetic.gif)

<img src="docs/images/pitch_map_synthetic.png" alt="Pitch map of the same synthetic delivery" width="260">

*Both images use a simulated delivery, not real footage. The simulated ball averaged 112 km/h and bounced 6.5 m from the batter's stumps. The project's own code measured 114 km/h and 6.5 m.*

What works now, from a view B video:

- Release and bounce, both found in the same video
- Ball detection by movement, made for a white ball, only in the area above the pitch
- Ball path, with false detections removed and missed frames filled
- **Average speed (release to bounce)**. This is not the release speed, which is higher because the ball slows down in the air.
- Line and length on a pitch map

**Results on real bowling videos are not available yet.** In simulated deliveries at 120 fps, with 1 to 2 px of noise and 20 to 30% of ball positions missing, the bounce was found in 58 of 60 cases and the speed was at most 4.6 km/h off. Those tests assume that the ball is detected and that the release frame and position are exact. In separate rendered videos with trees and a bowler, the motion detector saw the white ball in at least 97% of the frames.

### Run it

Mark the pitch corners once, as described under [Two camera views](#two-camera-views), then:

```
uv run python scripts/run_phase3.py path/to/view_b.mp4 --arm right --batter right
```

`--batter` decides which side is off and which is leg. Three files are saved in `outputs/`:

- `<video name>_ball.mp4`: the video with the ball path, bounce and average speed (release to bounce)
- `<video name>_pitch_map.png`: the pitch map
- `<video name>_ball_report.json`: all measurements

| Length | Distance from the batter's stumps |
|---|---|
| Yorker | under 2 m |
| Full | 2 to 6 m |
| Good | 6 to 8 m |
| Back of a length | 8 to 10 m |
| Short | over 10 m |

## Phase 4: coach feedback and voice

The coach turns the measurements of one delivery into a short summary, strengths, improvements with drills, and a spoken version in English or Urdu.

1. Get a key at [console.groq.com/keys](https://console.groq.com/keys) and set `GROQ_API_KEY` in `.env`.
2. Analyze view A, view B or both with the scripts above.
3. Run the coach on the saved reports:

```
uv run python scripts/run_coach.py --action-report outputs/a_report.json --ball-report outputs/b_ball_report.json --language ur
```

It saves `<name>_coach_<language>.json` and an MP3 file. Use `--no-voice` for text only.

**What leaves your computer:** the measurements (numbers and categories, never video) go to Groq, and the spoken text goes to Microsoft's Edge voice service. The analysis itself runs locally.

The model and voices are set in `.env` (`LLM_MODEL`, `TTS_VOICE_ENGLISH`, `TTS_VOICE_URDU`).

## Limitations

- The coach feedback is written by a language model and can be wrong. It only receives the measurements, and an unrealistic speed is left out.

- Elbow angles come from a single 2D side-on camera, so they are an approximation. The comparison with the ICC 15° limit is coaching guidance only, never an official ICC verdict.
- Small errors in the detected joints can still change the elbow extension by several degrees after smoothing, most of all in low frame rate videos.
- The no-ball check uses the ankle, not the heel, so it answers "too close to call" within a margin (10 cm by default, `NO_BALL_MARGIN_CM`). It is not an umpiring decision. Set `BOWLER_HEIGHT_CM` for each bowler.
- The ball is found by its movement, which needs a completely still camera and a ball that stands out from the background. This has been tested on rendered scenes with swaying trees and a moving bowler, not on real footage.
- With the white filter off (`BALL_WHITE_FILTER=false`), the bowler's hands can be mistaken for the ball when no ball is visible.
- The YOLO detector (`BALL_DETECTOR=yolo`) is an alternative for larger balls. In a quick check with drawn balls it only found those of 12 px or more, while a real ball is about 4 px wide at the bounce in 1280 px frames.
- The average speed (release to bounce) assumes that the ball is released 1.5 m past the bowling crease (`RELEASE_POSITION_METERS`). Being 0.5 m off changes the result by about 4%.
- A full toss has no bounce, so it has no average speed (release to bounce) and no pitch map.
- The release frame is estimated from the bowling arm, not from the ball.
