"""Nabz-Nama - patient face-ID and behaviour memory.

What it does
  1. IDENTITY  : every camera frame is matched against enrolled patients (dlib ResNet face embeddings,
                 128-d, ~99.4% LFW). A patient is only "verified" after several consistent frames.
  2. BEHAVIOUR : 68 facial landmarks -> 13 expression/head-pose features, measured as deviation from
                 that patient's own neutral face (captured at enrolment).
  3. LEARNING  : when a caregiver logs what the patient needed (e.g. "Gave water") the facial behaviour
                 shown just before is stored for THAT patient. After MIN_SAMPLES logs it is "learned".
  4. ALERTS    : when a verified patient shows a learned behaviour again, an alert fires instantly
                 ("Patient A is frowning -> usually needs water"). Caregiver feedback (confirm / false
                 alarm) keeps refining the memory.

Run:  pip install -r requirements.txt && python app.py   ->  http://localhost:8000
No ECG / vitals / demo data is used anywhere. All data stays on this machine in ./data
"""
import asyncio, base64, collections, json, math, re, threading, time, uuid
from pathlib import Path
from typing import List, Optional

import cv2
import dlib
import face_recognition_models as frm
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

BASE = Path(__file__).parent
DATA = BASE / "data"; FACES = DATA / "faces"
for d in (DATA, FACES): d.mkdir(parents=True, exist_ok=True)
PATIENTS_F, LOG_F, ALERTS_F = DATA / "patients.json", DATA / "behavior_log.json", DATA / "alerts.json"

# ---------------------------------------------------------------- tunables
MATCH_DIST = 0.50      # face-embedding distance <= this => same person (dlib default is 0.60; 0.50 is stricter)
DUP_DIST = 0.50        # enrolment refuses a face that already matches another patient
VERIFY_FRAMES = 3      # identity must agree in 3 of the last 5 frames before a patient is "verified"
MIN_ENROL_FRAMES = 4   # usable face frames needed to enrol
MIN_SAMPLES = 2        # logs of the same need before the behaviour counts as "learned"
DEADZONE = 0.8         # ignore facial deviations smaller than this many "noise units"
ACT_MIN = 1.2          # minimum facial activity for a sample to be learnable / matchable
COS_T = 0.85           # cosine similarity needed to call live behaviour == learned behaviour
STRENGTH_MIN = 0.5     # live expression must be >= 50% as strong as the learned one
HOLD_FRAMES = 3        # consecutive matching frames before an alert fires
COOLDOWN_S = 20        # same alert is not repeated for this long
EMA = 0.5              # temporal smoothing of landmark features

NEEDS = {  # key -> (English, Urdu)
    "water": ("needs water", "پانی کی ضرورت"),
    "pain_relief": ("needs pain relief", "درد کی دوا کی ضرورت"),
    "reposition": ("needs to be repositioned", "کروٹ بدلنے کی ضرورت"),
    "suction": ("needs airway suction", "سانس کی نالی صاف کرنے کی ضرورت"),
    "washroom": ("needs the washroom", "واش روم کی ضرورت"),
    "food": ("needs food", "کھانے کی ضرورت"),
    "temperature": ("is too hot or cold", "کمرے کا درجہ حرارت"),
}

# ---------------------------------------------------------------- models (all ship inside pip packages)
DET = dlib.get_frontal_face_detector()
SP = dlib.shape_predictor(frm.pose_predictor_model_location())
ENC = dlib.face_recognition_model_v1(frm.face_recognition_model_location())
LOCK = threading.RLock()

# ---------------------------------------------------------------- tiny JSON store
def jload(p, default):
    try: return json.loads(p.read_text(encoding="utf-8"))
    except Exception: return default

def jsave(p, obj):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8"); tmp.replace(p)

def need_label(key):
    return NEEDS[key][0] if key in NEEDS else key.replace("_", " ")

def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "other"

# ---------------------------------------------------------------- vision
def decode(b: bytes):
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("bad image")
    return img

def b64img(s: str):
    return decode(base64.b64decode(s.split(",", 1)[-1]))

def find_face(bgr):
    """Return (rgb, shape, rect) of the most confident face, or None."""
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    rects, scores, _ = DET.run(rgb, 0, 0.0)
    if not len(rects): return None
    i = int(np.argmax([s * max(r.width(), 1) for r, s in zip(rects, scores)]))
    if scores[i] < 0.3: return None
    return rgb, SP(rgb, rects[i]), rects[i]

def embed(rgb, shape):
    return np.array(ENC.compute_face_descriptor(rgb, shape, 1), float)

FEATURES = ["brow_height", "inner_brow_height", "brow_slope", "brow_gap", "eye_open", "mouth_width", "mouth_open",
            "mouth_corner_drop", "upper_lip", "jaw_drop", "head_yaw", "head_pitch", "head_roll"]
# typical frame-to-frame / person-to-person noise for each feature (inter-ocular-distance units)
SCALE = np.array([.030, .030, .030, .030, .040, .060, .030, .030, .030, .050, .060, .050, .080])

def features(shape):
    p = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], float)
    el, er = p[36:42].mean(0), p[42:48].mean(0); c = (el + er) / 2
    roll = math.atan2(er[1] - el[1], er[0] - el[0]); iod = max(np.linalg.norm(p[45] - p[36]), 1.0)
    cr, sr = math.cos(roll), math.sin(roll)
    q = (p - c) @ np.array([[cr, sr], [-sr, cr]]).T / iod  # roll-corrected, scale-free, y grows downward
    ey_l, ey_r = q[36:42, 1].mean(), q[42:48, 1].mean()
    ear = lambda a, b, cc, d, e, f: (abs(q[b, 1] - q[f, 1]) + abs(q[cc, 1] - q[e, 1])) / (2 * max(abs(q[d, 0] - q[a, 0]), 1e-3))
    f = [((ey_l - q[17:22, 1].mean()) + (ey_r - q[22:27, 1].mean())) / 2,
         (ey_l + ey_r) / 2 - (q[21, 1] + q[22, 1]) / 2,
         ((q[21, 1] - q[17, 1]) + (q[22, 1] - q[26, 1])) / 2,
         abs(q[22, 0] - q[21, 0]),
         (ear(36, 37, 38, 39, 40, 41) + ear(42, 43, 44, 45, 46, 47)) / 2,
         abs(q[54, 0] - q[48, 0]),
         abs(q[66, 1] - q[62, 1]),
         (q[48, 1] + q[54, 1]) / 2 - (q[51, 1] + q[57, 1]) / 2,
         q[51, 1] - q[33, 1],
         q[8, 1] - q[33, 1],
         q[30, 0],
         q[30, 1] / max(q[8, 1], 1e-3),
         roll]
    return np.array(f, float), p, iod

CUES = [  # (feature index, sign, threshold in noise units, text)
    (2, +1, 1.2, "frowning (brows pulled down)"), (1, -1, 1.2, "frowning (brows pulled down)"), (3, -1, 1.5, "brows pinched together"),
    (0, +1, 1.5, "brows raised"), (4, -1, 1.5, "eyes narrowed / squeezed"), (4, +1, 1.5, "eyes wide open"),
    (7, +1, 1.5, "mouth corners down"), (7, -1, 1.5, "smiling"), (6, +1, 1.5, "mouth open"), (9, +1, 1.8, "jaw dropped"),
    (5, -1, 1.5, "lips pursed / pressed"), (5, +1, 1.5, "lips stretched"),
    (10, +1, 1.8, "head turned to one side"), (10, -1, 1.8, "head turned to the other side"),
    (11, +1, 1.8, "head tilted down"), (11, -1, 1.8, "head tilted up"), (12, +1, 1.8, "head tilted sideways"), (12, -1, 1.8, "head tilted sideways"),
]

def cues_of(d):
    out = []
    for i, s, t, txt in CUES:
        if s * d[i] >= t and txt not in out: out.append(txt)
    return out

def unit(v):
    n = np.linalg.norm(v); return v / n if n > 1e-9 else v

# ---------------------------------------------------------------- stores
def patients(): return jload(PATIENTS_F, {})
def log_items(): return jload(LOG_F, [])
def alert_items(): return jload(ALERTS_F, [])

def public_patient(p, logs=None):
    logs = [l for l in (log_items() if logs is None else logs) if l["patient_id"] == p["id"]]
    habits = habits_of(p["id"], logs)
    return dict(id=p["id"], name=p["name"], notes=p.get("notes", ""), created=p["created"], faces=len(p["templates"]),
                photo=f"/api/patients/{p['id']}/photo", log_count=len(logs), habits=habits,
                last_seen=p.get("last_seen"))

def habits_of(pid, logs):
    """Per-need memory for one patient: how many samples, is it learned, what does the face do."""
    g = {}
    for l in logs:
        if l["patient_id"] == pid and l.get("kind", "positive") == "positive": g.setdefault(l["need"], []).append(l)
    out = []
    for need, ls in sorted(g.items(), key=lambda kv: -len(kv[1])):
        good = [l for l in ls if l.get("usable")]
        proto = np.mean([l["vec"] for l in good], axis=0) if good else None
        out.append(dict(need=need, label=need_label(need), urdu=NEEDS.get(need, ("", ""))[1], logs=len(ls), samples=len(good),
                        learned=len(good) >= MIN_SAMPLES, required=MIN_SAMPLES,
                        cues=cues_of(proto) if proto is not None else []))
    return out

# ---------------------------------------------------------------- live session state
def fresh_session():
    return dict(votes=collections.deque(maxlen=5), pid=None, verified=False, last_face=0.0, ema=None,
                buf=collections.deque(maxlen=60), hold={}, cool={}, d=None, dist=None)
SES = fresh_session()

def deviation(p, f):
    neutral, std = np.array(p["neutral"]), np.array(p["neutral_std"])
    scale = np.maximum(SCALE, 1.5 * std)
    d = (f - neutral) / scale
    return np.sign(d) * np.maximum(np.abs(d) - DEADZONE, 0)

def identify(emb, pats):
    best = None
    for p in pats.values():
        dist = float(min(np.linalg.norm(np.array(t) - emb) for t in p["templates"]))
        if best is None or dist < best[1]: best = (p, dist)
    return best

def conf_of(dist): return float(np.clip(1 - dist / 0.6, 0, 1))

def analyse(bgr):
    h, w = bgr.shape[:2]
    with LOCK:
        S = SES; now = time.time(); pats = patients()
        r = find_face(bgr)
        if r is None:
            if now - S["last_face"] > 3:
                S.update(votes=collections.deque(maxlen=5), pid=None, verified=False, ema=None, d=None); S["buf"].clear(); S["hold"].clear()
            return dict(status="no_face", message="No face in view")
        rgb, shape, rect = r; S["last_face"] = now
        f, pts, iod = features(shape)
        S["ema"] = f if S["ema"] is None else EMA * f + (1 - EMA) * S["ema"]
        emb = embed(rgb, shape)
        best = identify(emb, pats) if pats else None
        cand = best[0]["id"] if best and best[1] <= MATCH_DIST else None
        S["votes"].append(cand)
        top = collections.Counter(S["votes"]).most_common(1)[0]
        base = dict(box=[rect.left() / w, rect.top() / h, rect.width() / w, rect.height() / h],
                    landmarks=(pts / [w, h]).round(4).tolist(), nearest=best[0]["name"] if best else None,
                    distance=round(best[1], 3) if best else None)
        if top[0] is None:  # majority of recent frames match nobody
            S.update(pid=None, verified=False, d=None); S["buf"].clear(); S["hold"].clear()
            return dict(status="unknown", message="Unrecognised person - not an enrolled patient", **base)
        if top[1] < VERIFY_FRAMES:
            S.update(pid=None, verified=False)
            return dict(status="verifying", message="Verifying identity...", **base)
        pid = top[0]; p = pats[pid]
        if S["pid"] != pid:  # new patient in front of the camera -> fresh behaviour memory
            S.update(pid=pid, verified=True); S["buf"].clear(); S["hold"].clear()
        S["verified"] = True
        dist = best[1] if best[0]["id"] == pid else MATCH_DIST
        d = deviation(p, S["ema"]); act = float(np.linalg.norm(d)); S["d"] = d
        S["buf"].append((now, d, act))
        p["last_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if now - S.get("_ls", 0) > 30: S["_ls"] = now; jsave(PATIENTS_F, pats)
        logs = log_items()
        matches, alert = match_habits(p, d, act, logs, now)
        return dict(status="verified", patient=dict(id=pid, name=p["name"], distance=round(dist, 3), confidence=round(conf_of(dist), 2)),
                    cues=cues_of(d), activity=round(act, 2), matches=matches, alert=alert,
                    features={n: round(float(v), 2) for n, v in zip(FEATURES, d)}, **base)

def match_habits(p, d, act, logs, now):
    S = SES; pid = p["id"]; matches = []; alert = None
    pos, neg = {}, {}
    for l in logs:
        if l["patient_id"] != pid or not l.get("usable"): continue
        (neg if l.get("kind") == "negative" else pos).setdefault(l["need"], []).append(np.array(l["vec"]))
    for need, vs in pos.items():
        if len(vs) < MIN_SAMPLES: continue
        if act < ACT_MIN * 0.8: S["hold"][need] = 0; continue
        proto = np.mean(vs, axis=0); pn = np.linalg.norm(proto)
        score = max(float(unit(d) @ unit(proto)), max(float(unit(d) @ unit(v)) for v in vs) - 0.02)
        strength = float(np.linalg.norm(d) / max(pn, 1e-6))
        if need in neg and max(float(unit(d) @ unit(v)) for v in neg[need]) > score: score = 0.0  # looks like a past false alarm
        hit = score >= COS_T and strength >= STRENGTH_MIN
        S["hold"][need] = S["hold"].get(need, 0) + 1 if hit else 0
        if score > 0.6: matches.append(dict(need=need, label=need_label(need), score=round(score, 2), hold=S["hold"][need]))
        if S["hold"][need] >= HOLD_FRAMES and now - S["cool"].get(need, 0) > COOLDOWN_S and alert is None:
            S["cool"][need] = now; S["hold"][need] = 0
            aid = uuid.uuid4().hex[:8]; cues = cues_of(d)
            alert = dict(id=aid, patient_id=pid, patient=p["name"], need=need, label=need_label(need), urdu=NEEDS.get(need, ("", ""))[1],
                         score=round(score, 2), samples=len(vs), cues=cues, ts=now, time=time.strftime("%H:%M:%S"), status="open",
                         message=f"{p['name']} {need_label(need)}" + (f" - {', '.join(cues)}" if cues else ""), vec=d.round(3).tolist())
            al = alert_items(); al.append(alert); jsave(ALERTS_F, al)
    matches.sort(key=lambda m: -m["score"])
    return matches, alert

# ---------------------------------------------------------------- API
app = FastAPI(title="Nabz-Nama Patient Memory")

@app.get("/")
def index(): return FileResponse(BASE / "index.html")

@app.post("/api/frame")
async def frame(req: Request):
    try: bgr = decode(await req.body())
    except Exception: raise HTTPException(400, "bad image")
    return await asyncio.to_thread(analyse, bgr)

class EnrolIn(BaseModel):
    name: str
    notes: str = ""
    images: List[str]
    force: bool = False

def collect(images):
    embs, feats, crop = [], [], None
    for s in images:
        try: bgr = b64img(s)
        except Exception: continue
        r = find_face(bgr)
        if r is None: continue
        rgb, shape, rect = r
        embs.append(embed(rgb, shape)); feats.append(features(shape)[0])
        if crop is None:
            m = int(rect.width() * .35); h, w = bgr.shape[:2]
            crop = bgr[max(0, rect.top() - m):min(h, rect.bottom() + m), max(0, rect.left() - m):min(w, rect.right() + m)]
    return embs, feats, crop

@app.post("/api/patients")
def enrol(p: EnrolIn):
    name = p.name.strip()
    if not name: raise HTTPException(422, "Patient name is required")
    with LOCK:
        embs, feats, crop = collect(p.images)
        if len(embs) < MIN_ENROL_FRAMES:
            raise HTTPException(422, f"Only {len(embs)} usable face frames (need {MIN_ENROL_FRAMES}). Face the camera in good light.")
        pats = patients()
        if not p.force and pats:
            m = identify(np.mean(embs, axis=0), pats)
            if m and m[1] <= DUP_DIST:
                raise HTTPException(409, f"This face already matches enrolled patient '{m[0]['name']}'. Enrol anyway only if it is a different person.")
        pid = uuid.uuid4().hex[:8]; F = np.array(feats)
        pats[pid] = dict(id=pid, name=name, notes=p.notes, created=time.strftime("%Y-%m-%d %H:%M"), templates=[e.tolist() for e in embs],
                         neutral=np.median(F, axis=0).tolist(), neutral_std=F.std(axis=0).tolist(), last_seen=None)
        if crop is not None: cv2.imwrite(str(FACES / f"{pid}.jpg"), cv2.resize(crop, (240, int(240 * crop.shape[0] / crop.shape[1]))))
        jsave(PATIENTS_F, pats)
        return public_patient(pats[pid], [])

@app.post("/api/patients/{pid}/recalibrate")
def recal(pid: str, p: EnrolIn):
    """Add more face samples and re-measure the neutral (resting) face."""
    with LOCK:
        pats = patients()
        if pid not in pats: raise HTTPException(404, "unknown patient")
        embs, feats, _ = collect(p.images)
        if len(embs) < MIN_ENROL_FRAMES: raise HTTPException(422, "Not enough usable face frames")
        m = identify(np.mean(embs, axis=0), {pid: pats[pid]})
        if m[1] > MATCH_DIST: raise HTTPException(409, "This face does not match the patient being recalibrated")
        F = np.array(feats); pats[pid]["templates"] = (pats[pid]["templates"] + [e.tolist() for e in embs])[-30:]
        pats[pid]["neutral"], pats[pid]["neutral_std"] = np.median(F, axis=0).tolist(), F.std(axis=0).tolist()
        jsave(PATIENTS_F, pats); SES.update(**fresh_session())
        return public_patient(pats[pid])

@app.get("/api/patients")
def list_patients():
    with LOCK:
        logs = log_items(); return [public_patient(p, logs) for p in patients().values()]

@app.get("/api/patients/{pid}/photo")
def photo(pid: str):
    f = FACES / f"{pid}.jpg"
    if not re.fullmatch(r"[0-9a-f]{8}", pid) or not f.exists(): raise HTTPException(404)
    return Response(f.read_bytes(), media_type="image/jpeg")

@app.delete("/api/patients/{pid}")
def delete_patient(pid: str):
    with LOCK:
        pats = patients()
        if pid not in pats: raise HTTPException(404, "unknown patient")
        del pats[pid]; jsave(PATIENTS_F, pats)
        jsave(LOG_F, [l for l in log_items() if l["patient_id"] != pid]); jsave(ALERTS_F, [a for a in alert_items() if a["patient_id"] != pid])
        (FACES / f"{pid}.jpg").unlink(missing_ok=True); SES.update(**fresh_session())
    return {"ok": True}

class LogIn(BaseModel):
    need: str
    caregiver: str = "Caregiver"
    notes: str = ""

@app.post("/api/log")
def add_log(b: LogIn):
    """Caregiver says what the *currently verified* patient needed -> remember the facial behaviour for that patient."""
    key = b.need if b.need in NEEDS else slug(b.need)
    with LOCK:
        S = SES
        if not S["verified"] or S["pid"] is None: raise HTTPException(400, "No verified patient in front of the camera. Identity must be verified before logging.")
        pats = patients(); p = pats.get(S["pid"])
        if p is None: raise HTTPException(400, "Patient no longer exists")
        buf = [x for x in S["buf"] if time.time() - x[0] <= 8]  # only the last 8 s of behaviour
        if len(buf) < 3: raise HTTPException(400, "Need a couple of seconds of face data first")
        best, bi = -1, None  # strongest 1.5 s window of recent behaviour = the expression that led to the need
        for i in range(len(buf)):
            win = [x for x in buf if buf[i][0] - 1.5 <= x[0] <= buf[i][0]]
            a = np.mean([x[2] for x in win])
            if a > best: best, bi, bw = a, i, win
        vec = np.mean([x[1] for x in bw], axis=0); act = float(np.linalg.norm(vec)); usable = act >= ACT_MIN
        entry = dict(id=uuid.uuid4().hex[:8], patient_id=p["id"], patient=p["name"], ts=time.time(), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                     need=key, label=need_label(key), caregiver=b.caregiver or "Caregiver", notes=b.notes, kind="positive",
                     cues=cues_of(vec), activity=round(act, 2), usable=usable, vec=vec.round(3).tolist(), source="caregiver")
        items = log_items(); items.append(entry); jsave(LOG_F, items)
        hab = next(h for h in habits_of(p["id"], items) if h["need"] == key)
        msg = (f"Remembered for {p['name']}: {', '.join(entry['cues']) or 'facial change'} -> {need_label(key)}. "
               + ("LEARNED - alerts are now active." if hab["learned"] else f"{hab['samples']}/{MIN_SAMPLES} samples; log it once more to activate alerts."))
        if not usable: msg = f"Logged, but no clear facial change was visible (activity {act:.1f}), so it was NOT used for learning. Log it while the patient is showing the behaviour."
        return dict(entry=entry, habit=hab, usable=usable, message=msg)

@app.get("/api/log")
def get_log(patient_id: Optional[str] = None):
    with LOCK:
        items = [l for l in log_items() if not patient_id or l["patient_id"] == patient_id]
        return [{k: v for k, v in l.items() if k != "vec"} for l in items][::-1][:300]

@app.delete("/api/log/{lid}")
def del_log(lid: str):
    with LOCK: jsave(LOG_F, [l for l in log_items() if l["id"] != lid])
    return {"ok": True}

@app.get("/api/alerts")
def get_alerts(patient_id: Optional[str] = None):
    with LOCK:
        return [{k: v for k, v in a.items() if k != "vec"} for a in alert_items() if not patient_id or a["patient_id"] == patient_id][::-1][:300]

class FbIn(BaseModel):
    result: str  # confirmed | false_alarm
    caregiver: str = "Caregiver"

@app.post("/api/alerts/{aid}/feedback")
def feedback(aid: str, b: FbIn):
    if b.result not in ("confirmed", "false_alarm"): raise HTTPException(422, "result must be confirmed or false_alarm")
    with LOCK:
        al = alert_items(); a = next((x for x in al if x["id"] == aid), None)
        if a is None: raise HTTPException(404, "unknown alert")
        a["status"] = b.result; jsave(ALERTS_F, al)
        vec = np.array(a["vec"]); items = log_items()
        items.append(dict(id=uuid.uuid4().hex[:8], patient_id=a["patient_id"], patient=a["patient"], ts=time.time(), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                          need=a["need"], label=a["label"], caregiver=b.caregiver, notes="auto: alert " + b.result.replace("_", " "),
                          kind="positive" if b.result == "confirmed" else "negative", cues=a["cues"], activity=round(float(np.linalg.norm(vec)), 2),
                          usable=True, vec=a["vec"], source="alert_feedback"))
        jsave(LOG_F, items)
    return {"ok": True, "status": b.result}

@app.get("/api/needs")
def needs(): return [dict(key=k, label=v[0], urdu=v[1]) for k, v in NEEDS.items()]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
