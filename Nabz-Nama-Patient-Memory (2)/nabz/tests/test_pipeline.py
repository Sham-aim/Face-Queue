"""End-to-end test with a real face image (skimage astronaut) - enrol, verify identity, learn a behaviour, get an alert."""
import sys, base64, time, shutil, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from skimage import data
import app as A
from fastapi.testclient import TestClient
shutil.rmtree(A.DATA, ignore_errors=True); A.DATA.mkdir(); A.FACES.mkdir()
c = TestClient(A.app)
img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
face = img[40:230, 100:300]; face = cv2.resize(face, (480, 504))
def jpg(im): return cv2.imencode(".jpg", im)[1].tobytes()
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(jpg(im)).decode()
rng = np.random.default_rng(0)
def variant(im): return np.clip(im.astype(float) * rng.uniform(.9, 1.1) + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
# enrol
r = c.post("/api/patients", json=dict(name="Patient A", images=[b64(variant(face)) for _ in range(8)]))
print("enrol", r.status_code, r.json().get("name"), r.json().get("faces")); assert r.status_code == 200
pid = r.json()["id"]
# duplicate enrolment must be refused
r = c.post("/api/patients", json=dict(name="Clone", images=[b64(variant(face)) for _ in range(6)])); print("dup", r.status_code); assert r.status_code == 409
# unknown frame before verification
for i in range(4): out = c.post("/api/frame", content=jpg(variant(face))).json()
print("status", out["status"], out.get("patient"), out.get("distance")); assert out["status"] == "verified"
# logging with neutral face -> not usable
r = c.post("/api/log", json=dict(need="water")); print("log neutral:", r.status_code, r.json())
# simulate "frown" by directly manipulating the smoothed features -> deviation vector
S = A.SES; p = A.patients()[pid]
frown = np.zeros(13); frown[[0, 1, 2, 3, 7]] = [-3, -3.5, 3.5, -3, 2.5]
def inject(vec, n=6):
    S['buf'].clear()
    for _ in range(n):
        S["buf"].append((time.time(), vec + rng.normal(0, .15, 13), float(np.linalg.norm(vec))))
        time.sleep(.05)
inject(frown); r = c.post("/api/log", json=dict(need="water", caregiver="Nurse")).json(); print(r["message"]); assert r["usable"]
inject(frown * 1.1); r = c.post("/api/log", json=dict(need="water")).json(); print(r["message"]); assert r["habit"]["learned"]
print("habit cues:", r["habit"]["cues"])
# a different behaviour -> pain
smile_open = np.zeros(13); smile_open[[6, 9, 4]] = [4, 3, 3]
inject(smile_open); print(c.post("/api/log", json=dict(need="pain_relief")).json()["message"])
# replay learned frown through real matching
logs = A.log_items(); alerts = []
t = time.time()
for i in range(5):
    d = frown + rng.normal(0, .15, 13)
    m, al = A.match_habits(p, d, float(np.linalg.norm(d)), logs, t + i * .3)
    if al: alerts.append(al)
print("matches", m[:2]); assert alerts and alerts[0]["need"] == "water", "alert should fire for learned frown"
print("ALERT:", alerts[0]["message"])
# neutral must NOT alert, and cooldown prevents a repeat
t2 = t + 100; fired = 0
for i in range(10):
    d = rng.normal(0, .2, 13); _, al = A.match_habits(p, d, float(np.linalg.norm(d)), logs, t2 + i); fired += bool(al)
print("neutral alerts:", fired); assert fired == 0
# false alarm feedback creates negative sample
r = c.post(f"/api/alerts/{alerts[0]['id']}/feedback", json=dict(result="false_alarm")); print("feedback", r.json())
print("patients:", c.get("/api/patients").json()[0]["habits"])
print("ALL OK")
