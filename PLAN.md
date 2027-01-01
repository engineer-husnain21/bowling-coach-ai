# Bowling Coach AI: Build Plan

Each step is one commit. Do them in order, run checks, tick the box, commit, push.
Stop at the end of every phase for review.

**Weekend target (Sunday night):** Phase 0 to 4 plus Phase 4.5 (Streamlit demo). Phase 5 to 7 are for next week.

---

## Phase 0: Project setup

- [x] `chore: initialize repo with readme, gitignore and claude guide`
- [x] `chore: add pyproject with ruff, mypy and pytest config`
- [x] `chore: add pre-commit hooks for ruff and mypy`
- [x] `chore: scaffold app and tests folders with init files`
- [x] `feat(core): add settings with pydantic-settings and env example`
- [x] `feat(core): add shared logger`
- [x] `feat(core): add custom exception classes`
- [x] `ci: add github actions workflow for lint, types and tests`

## Phase 1: Pose and arm action

- [x] `feat(schemas): add video metadata and frame models`
- [x] `feat(schemas): add keypoint and pose frame models`
- [x] `feat(preprocessors): add base preprocessor`
- [x] `feat(preprocessors): add frame extraction preprocessor`
- [x] `feat(preprocessors): add optical flow video stabilizer`
- [x] `test(preprocessors): add stabilizer unit tests`
- [x] `feat(detectors): add pose detector protocol`
- [x] `feat(detectors): add yolo pose detector`
- [x] `test(detectors): add pose detector tests with fake model`
- [x] `feat(analyzers): add base analyzer`
- [x] `feat(analyzers): add elbow angle calculation to arm action analyzer`
- [x] `feat(analyzers): add icc 15 degree extension check`
- [x] `test(analyzers): add arm action analyzer tests`
- [x] `feat(analyzers): add release frame analyzer`
- [x] `test(analyzers): add release frame analyzer tests`
- [x] `feat(renderers): add skeleton overlay renderer`
- [x] `feat(repositories): add video repository for reading and saving files`
- [x] `feat(orchestrators): add bowling analysis orchestrator for phase 1`
- [x] `test(orchestrators): add orchestrator tests with fake components`
- [x] `feat(scripts): add run_phase1 cli for local videos`
- [x] `docs: add phase 1 results and skeleton overlay gif to readme`

## Phase 2: Pitch calibration

- [x] `feat(schemas): add pitch corners and calibration models`
- [x] `feat(analyzers): add pitch calibration analyzer with homography`
- [x] `test(analyzers): add pitch calibration tests`
- [x] `feat(scripts): add pitch corner picker tool`
- [x] `feat(analyzers): add run-up and front foot landing analyzer`
- [x] `test(analyzers): add run-up analyzer tests`
- [x] `feat(analyzers): add no ball analyzer for view a`
- [x] `test(analyzers): add no ball analyzer tests`
- [x] `feat(scripts): add popping crease picker tool`

## Phase 3: Ball tracking, speed and pitch map

- [x] `feat(orchestrators): connect run-up and no ball checks to the script`
- [x] `fix(detectors): follow the bowler instead of the first person seen`
- [x] `feat(schemas): add ball detection and trajectory models`
- [x] `feat(detectors): add ball detector protocol`
- [x] `feat(detectors): add yolo ball detector using sports ball class`
- [x] `test(detectors): add ball detector tests with fake model`
- [x] `feat(analyzers): add kalman filter ball trajectory analyzer`
- [x] `feat(analyzers): add bounce frame detection`
- [x] `test(analyzers): add trajectory analyzer tests`
- [x] `feat(analyzers): add ball speed analyzer`
- [x] `test(analyzers): add ball speed analyzer tests`
- [x] `feat(analyzers): add pitch map analyzer for line and length`
- [x] `test(analyzers): add pitch map analyzer tests`
- [x] `feat(renderers): add ball trajectory overlay renderer`
- [x] `feat(renderers): add pitch map renderer`
- [x] `feat(orchestrators): add ball and pitch steps to orchestrator`
- [x] `feat(scripts): add run_phase3 cli for view b videos`
- [x] `docs: add speed and pitch map results to readme`

## Phase 4: AI coach and voice

- [x] `feat(clients): add llm client protocol`
- [x] `feat(clients): add groq llm client`
- [x] `feat(core): add prompt loader`
- [x] `feat(prompts): add coach system prompt`
- [x] `feat(agents): add base agent`
- [x] `feat(agents): add coach agent for feedback from metrics`
- [x] `test(agents): add coach agent tests with fake llm`
- [x] `feat(clients): add tts client protocol`
- [x] `feat(clients): add edge tts client with english and urdu voices`
- [x] `feat(orchestrators): add coach and voice steps to orchestrator`
- [x] `feat(scripts): add run_coach cli for feedback and voice`

## Phase 4.5: Streamlit demo (weekend UI)

- [ ] `feat(ui): add streamlit app with video upload`
- [ ] `feat(ui): add pitch corner input on first frame`
- [ ] `feat(ui): show annotated video and metric cards`
- [ ] `feat(ui): show pitch map and coach feedback with audio`
- [ ] `docs: add weekend demo gif and run instructions to readme`

## Phase 5: API and database (next week)

- [ ] `feat(db): add sqlite session setup`
- [ ] `feat(models): add analysis job entity`
- [ ] `feat(repositories): add analysis job repository`
- [ ] `feat(schemas): add create analysis request and report response`
- [ ] `feat(services): add analysis service`
- [ ] `test(services): add analysis service tests`
- [ ] `feat(core): wire dependencies for di`
- [ ] `feat(middlewares): add request id, logging and error handler`
- [ ] `feat(routers): add analysis jobs endpoints`
- [ ] `feat(app): add main app setup`
- [ ] `test(integration): add upload to report flow test`

## Phase 6: Web UI (next week)

- [ ] `feat(web): scaffold nextjs app with tailwind`
- [ ] `feat(web): add video upload page`
- [ ] `feat(web): add pitch corner marking step`
- [ ] `feat(web): add job progress status`
- [ ] `feat(web): add results page with annotated video player`
- [ ] `feat(web): add metric cards for speed, elbow and release`
- [ ] `feat(web): add pitch map view`
- [ ] `feat(web): add coach feedback with voice playback`

## Phase 7: Ship (next week)

- [ ] `chore: add dockerfile and docker compose`
- [ ] `docs: add architecture diagram to readme`
- [ ] `docs: add demo gif, setup guide and limitations to readme`
- [ ] `chore: add sample clip and example output`
