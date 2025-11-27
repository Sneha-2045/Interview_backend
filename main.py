from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
from datetime import datetime
from io import BytesIO
from PIL import Image
import base64

# Optional YOLO detection (comment out if you don’t want it)
try:
    from ultralytics import YOLO
    yolo_model = YOLO("yolov8n.pt")
except Exception:
    yolo_model = None

app = FastAPI(title="Interview Backend ")

# Enable CORS for frontend (Vercel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # add your Vercel domain in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# In-memory storage
# --------------------------
templates: Dict[str, dict] = {}
sessions: Dict[str, dict] = {}
segments: Dict[str, list] = {}
proctor_events: Dict[str, list] = {}
reports: Dict[str, dict] = {}

# --------------------------
# Models
# --------------------------
class Question(BaseModel):
    id: str
    text: str
    expectedKeywords: List[str] = []
    timeLimitSec: int = 90

class Template(BaseModel):
    templateId: str
    title: str
    description: Optional[str] = ""
    language: str = "en-IN"
    questions: List[Question]

class StartReq(BaseModel):
    templateId: str
    userId: Optional[str] = None
    language: Optional[str] = "en-IN"

class TranscriptIn(BaseModel):
    sessionId: str
    questionId: str
    text: str
    startMs: Optional[int] = 0
    endMs: Optional[int] = 0

class FrameIn(BaseModel):
    sessionId: str
    imageBase64: str

class FinishIn(BaseModel):
    sessionId: str

# --------------------------
# Sample Template (fixed)
# --------------------------
templates["sde-entry-1"] = {
    "templateId": "sde-entry-1",
    "title": "SDE Entry Interview",
    "description": "Basic DSA + project questions",
    "language": "en-IN",
    "questions": [
        {"id": "q1", "text": "Introduce yourself and your best project.", "expectedKeywords": ["project", "team", "impact"], "timeLimitSec": 60},
        {"id": "q2", "text": "Explain time and space complexity of binary search.", "expectedKeywords": ["O(log n)", "space", "iterative"], "timeLimitSec": 60},
        {"id": "q3", "text": "What is a hash map and how does it handle collisions?", "expectedKeywords": ["hash", "collision", "chaining"], "timeLimitSec": 60},
        {"id": "q4", "text": "Describe an API you built and the biggest challenge.", "expectedKeywords": ["auth", "rate limit", "scaling"], "timeLimitSec": 60},
        {"id": "q5", "text": "Tell me about a failure and what you learned.", "expectedKeywords": ["learned", "feedback", "improve"], "timeLimitSec": 60},
    ],
}

# --------------------------
# Utility functions
# --------------------------
def detect_event(img: Image.Image):
    if yolo_model is None:
        return False, False
    results = yolo_model(img, verbose=False)
    person, phone = False, False
    for r in results:
        for cls_id, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            name = r.names[int(cls_id)]
            if name == "person" and conf > 0.6:
                person = True
            if name in ("cell phone", "mobile phone", "phone") and conf > 0.6:
                phone = True
    return person, phone

def score_session(template, segs, events):
    total_kw, matched_kw = 0, 0
    per_q = []
    for q in template["questions"]:
        qid = q["id"]
        text = " ".join([s["text"] for s in segs if s["questionId"] == qid]).lower()
        kws = q.get("expectedKeywords", [])
        hits = sum(1 for k in kws if k.lower() in text)
        per_q.append({"questionId": qid, "matched": hits, "total": len(kws)})
        total_kw += len(kws)
        matched_kw += hits
    content = int((matched_kw / total_kw) * 100) if total_kw else 0
    proctor_penalty = len(events) * 25
    proctor_score = max(0, 100 - proctor_penalty)
    overall = int(0.7 * content + 0.3 * proctor_score)
    return {
        "scores": {"overall": overall, "content": content, "proctoring": proctor_score},
        "flagged": len(events) > 0,
        "summary": f"Overall {overall} | Content {content} | Proctoring {proctor_score}",
    }

# --------------------------
# API Routes
# --------------------------

@app.get("/api/templates/{templateId}")
def get_template(templateId: str):
    t = templates.get(templateId)
    if not t:
        raise HTTPException(404, "Template not found")
    return t

@app.post("/api/interview/start")
def start(req: StartReq):
    if req.templateId not in templates:
        raise HTTPException(404, "Template not found")
    session_id = f"sess_{int(datetime.utcnow().timestamp())}"
    sessions[session_id] = {
        "templateId": req.templateId,
        "userId": req.userId,
        "status": "in_progress",
        "startedAt": datetime.utcnow(),
    }
    segments[session_id] = []
    proctor_events[session_id] = []
    template = templates[req.templateId]
    first_q = template["questions"][0]
    return {"sessionId": session_id, "question": first_q}

@app.post("/api/interview/transcript")
def save_transcript(seg: TranscriptIn):
    if seg.sessionId not in sessions:
        raise HTTPException(404, "Session not found")
    segments[seg.sessionId].append(seg.model_dump())
    return {"ok": True}

@app.post("/api/interview/frame")
def analyze_frame(data: FrameIn):
    if data.sessionId not in sessions:
        raise HTTPException(404, "Session not found")
    b64 = data.imageBase64.split(",")[-1]
    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    person, phone = detect_event(img)
    alert = None
    if person:
        proctor_events[data.sessionId].append({"type": "PERSON_DETECTED"})
        alert = "PERSON_DETECTED"
    if phone:
        proctor_events[data.sessionId].append({"type": "PHONE_DETECTED"})
        alert = "PHONE_DETECTED"
    if alert:
        sessions[data.sessionId]["status"] = "violated"
    return {"alert": alert}

@app.post("/api/interview/finish")
def finish(req: FinishIn):
    if req.sessionId not in sessions:
        raise HTTPException(404, "Session not found")
    sess = sessions[req.sessionId]
    tmpl = templates[sess["templateId"]]
    segs = segments.get(req.sessionId, [])
    events = proctor_events.get(req.sessionId, [])
    report = score_session(tmpl, segs, events)
    reports[req.sessionId] = report
    sessions[req.sessionId]["status"] = "completed"
    return {"ok": True, "report": report}

@app.get("/api/interview/report/{sessionId}")
def get_report(sessionId: str):
    r = reports.get(sessionId)
    if not r:
        raise HTTPException(404, "No report found")
    return r

@app.get("/healthz")
def health():
    return {"ok": True}
