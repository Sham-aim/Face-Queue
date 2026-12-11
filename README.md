# Nabz-Nama - Patient Face-ID & Behaviour Memory

Recognises each patient by face, remembers how *that* patient behaves when they need something
(e.g. "frowns = needs water"), and alerts the caregiver the moment a learned behaviour appears again.
No ECG, vitals or demo data. Runs fully on-device.

## Problem
Non-verbal patients (stroke, ventilation, dementia, sedation) cannot say what they need. Nurses learn each
patient's signals, but that knowledge is lost at shift change. This tool stores it per patient and acts on it.

## Features
- **Identity verification** by face (must agree in 3 of 5 frames); unknown faces are flagged; duplicate enrolment refused
- **Patient log**: caregiver taps what the patient needed; the facial behaviour just before is saved for that patient
- **Per-patient learning**: 2 logs of the same need = learned habit
- **Instant alerts** (banner + beep + voice, English/Urdu label) when a learned behaviour returns
- **Feedback loop**: "I attended" reinforces, "False alarm" teaches it not to repeat the mistake
- **Log tab** with every care log and alert per patient

## Changes made to the original project
**Removed**
- All ECG / heartbeat-wave code and charts, and every vitals feature (heart rate, breathing rate, SpO2, HRV)
- BIDMC / PhysioNet dataset download and the synthetic physiological generator
- Demo simulator (fake "Pain spike / Dehydration" states) and the demo/sensor control panel
- Shift-handover voice briefing (edge-tts), the old model-training code and its heavy dependencies (pandas, scipy, scikit-learn, requests, edge-tts)
- External web dependencies in the UI (Tailwind, Chart.js, Lucide, MediaPipe CDN): the UI is now one self-contained page

**Added**
- Face identity verification (enrol, recognise, "Unknown person" flag, duplicate-enrolment refusal)
- Patient log: one-tap care logging, custom needs, notes, per-patient log and alert history, delete/remove
- Per-patient behaviour learning from facial expressions (13 landmark features vs the patient's own neutral face)
- Instant learned-behaviour alerts (banner, beep, spoken message, Urdu label) with confirm / false-alarm feedback
- Automated end-to-end test (`tests/test_pipeline.py`) and `.gitignore` that keeps patient face data out of GitHub

## Bugs and problems fixed along the way
1. **Face models could not be downloaded** in the build environment (blocked hosts), so the design was changed to dlib models that install through pip. The project now needs no manual model downloads.
2. **Stale expression learned:** the "strongest behaviour window" could be taken from expressions many seconds old, so a log could save the wrong face. Fixed: only the last 8 seconds are used.
3. **Duplicate identities:** the same face could be enrolled twice under different names. Fixed: enrolment is refused when the face already matches a patient (unless forced).
4. **Flickering identity:** a single noisy frame could flip the patient. Fixed: identity must agree in 3 of the last 5 frames.
5. **False alerts on a neutral face:** noise could look like an expression. Fixed with a dead-zone, a minimum expression strength and a 3-frame hold; the test confirms 0 alerts on a neutral face.
6. **Alert spam:** the same alert could repeat every frame. Fixed with a 20 s cool-down.
7. **Repeated false alarms:** added "False alarm" feedback that stores a negative example so the same mistake is suppressed.
8. **Unusable logs:** logging with a neutral face would teach nothing. Fixed: such logs are saved but marked "not used".
9. **Stale state after patient change / no face:** behaviour buffer is cleared when the patient changes or the face leaves view.
10. **Test contamination:** test frames from one step leaked into the next; the buffer is now cleared between steps.
11. **UI polish:** unclear button labels ("to be repositioned") replaced with short action labels; patient names are HTML-escaped.

## Known limits (honest)
Expression reading uses 68 face landmarks and needs a reasonably frontal, well-lit face. Thresholds (`COS_T`, `DEADZONE`, `HOLD_FRAMES`) are at the top of `app.py` and should be tuned with real patients. Not a certified medical device.

## Project timeline
Build session with Claude: Sat 12 Dec 2026, about 35 minutes in total (times below are elapsed from session start).

Work done before this session (original ECG/vitals prototype, my own time): _add your real dates/hours here_.

| Elapsed | Work |
|---|---|
| +0:00 | Received the original project (FastAPI + single-page UI built around ECG/vitals, BIDMC dataset, demo simulator, handover voice briefing). Requirement: remove demo data and ECG, add patient log with face-based identity verification and learned-behaviour alerts. |
| +0:01 | Audited `app.py` and `index.html`; decided to drop all vitals/ECG/dataset code and rebuild around face identity + behaviour memory. |
| +0:01 - +0:02 | Tried to download pretrained face models (OpenCV YuNet/SFace, MediaPipe). Blocked by network limits in the build environment. |
| +0:02 - +0:09 | Switched design to dlib face embeddings + 68 landmarks (models ship inside pip packages, no manual downloads). Installed and verified dependencies (this step was slow, ~7 min). |
| +0:09 - +0:11 | Wrote the backend: identity matching with temporal verification, 13 landmark expression/head-pose features relative to each patient's neutral face, per-patient learning, alert engine with cool-down, JSON storage, REST API. |
| +0:11 | Wrote `tests/test_pipeline.py` (real-face enrol, identity verify, duplicate rejection, learn frown, alert fires, neutral face = no alert, false-alarm feedback). Found and fixed a bug: behaviour window could include expressions from too long ago (now last 8 s only). |
| +0:11 - +0:12 | Wrote the new UI (Monitor, Patients, Patient log tabs); no external CDN dependencies. |
| +0:12 | Browser test with a fake webcam: enrolment, identity "verified", overlay and log buttons working, no JS errors. Polished button labels. |
| +0:12 | Added `requirements.txt`, README, packaged the zip. |
| +0:26 - +0:35 | Local git commit, GitHub push steps, project name options, Devpost "Inspiration" text, this README. |

**Time spent:** about 35 minutes end to end (roughly 12 min design and environment work, 10 min backend + tests,
5 min frontend + browser test, 8 min packaging, git and submission text).

## Run

    pip install -r requirements.txt
    python app.py            # then open http://localhost:8000  (Chrome/Edge; allow the camera)

All face models ship inside the pip packages (no downloads). Data is stored locally in `./data`.

## How to use (60-second demo)
1. **Monitor -> Start camera.**  2. **Patients -> enter name -> Capture & enrol** (relaxed face, ~3 s).
3. Back on **Monitor** the patient is recognised ("Identity verified"). Unknown faces show "Unknown person".
4. When the patient frowns (etc.) and you give water, tap **Gave water**. The facial behaviour just before is saved for that patient.
5. Log it a second time -> habit shows **Learned - alerts on**.
6. Next time that patient makes the same face, a full-screen alert fires: *"Patient A needs water - frowning ..."* (beep + voice).
   Tap **I attended** (reinforces memory) or **False alarm** (teaches it not to repeat that mistake).
7. **Patient log** tab: every care log and every alert, per patient.

## How it works
- Identity: dlib ResNet 128-d face embedding, distance <= 0.50, must agree in 3 of 5 frames ("verified"). Enrolment rejects a face that already matches another patient.
- Behaviour: 68 landmarks -> 13 features (brows, eyes, mouth, jaw, head pose), measured relative to the patient's own neutral face.
- Learning: per-patient, per-need memory (>= 2 logs = learned). Match = cosine similarity >= 0.85 held for 3 frames, 20 s cool-down.
- Tunables are constants at the top of `app.py`.

Test: `python tests/test_pipeline.py`
