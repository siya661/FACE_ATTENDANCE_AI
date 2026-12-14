"""FaceAttend AI - BACKEND
Dataset load, auto-training (PCA eigenfaces + classifier), face detection,
recognition aur SQLite attendance database. Camera ki zarurat nahi."""
import contextlib
import datetime as dt
import os
import sqlite3

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
ENROLL_DIR = os.path.join(DATA, "enrolled")
MODEL_PATH = os.path.join(DATA, "face_model.joblib")
DB_PATH = os.path.join(DATA, "attendance.db")
STUDENTS_CSV = os.path.join(BASE, "dataset.csv")
os.makedirs(ENROLL_DIR, exist_ok=True)

FACE = 64  # face size for the model

# palette in BGR (OpenCV) for drawing boxes
BGR_ACCENT = (60, 105, 210)   # #D2693C
BGR_SOFT = (103, 160, 232)    # #E8A067
BGR_CREAM = (219, 233, 252)   # #FCE9DB
BGR_DARK = (14, 31, 59)       # #3B1F0E
BGR_BROWN = (34, 78, 161)     # #A14E22

NAMES = [
    "Aarav Sharma", "Vivaan Gupta", "Aditya Verma", "Vihaan Singh", "Arjun Mehta",
    "Sai Reddy", "Reyansh Kapoor", "Ayaan Khan", "Krishna Yadav", "Ishaan Joshi",
    "Ananya Iyer", "Diya Patel", "Saanvi Nair", "Aadhya Bose", "Kiara Malhotra",
    "Myra Chopra", "Anika Desai", "Navya Rao", "Riya Sethi", "Pari Bansal",
    "Rohan Das", "Kabir Arora", "Dev Mishra", "Yash Tiwari", "Harsh Jain",
    "Karan Bhatia", "Manav Saxena", "Nikhil Pandey", "Pranav Kulkarni", "Tanmay Ghosh",
    "Simran Kaur", "Tanvi Shah", "Neha Agarwal", "Pooja Menon", "Kavya Pillai",
    "Ishita Dutta", "Meera Thakur", "Sneha Rawat", "Aarohi Sinha", "Zoya Ansari",
]


# ------------------------------------------------------------------ students
def ensure_students():
    if not os.path.exists(STUDENTS_CSV):
        df = pd.DataFrame({
            "student_id": range(len(NAMES)),
            "name": NAMES,
            "roll_no": [f"CS{2601 + i}" for i in range(len(NAMES))],
            "source": "demo",
        })
        df.to_csv(STUDENTS_CSV, index=False)


def get_students():
    ensure_students()
    return pd.read_csv(STUDENTS_CSV)


def add_student(name, roll):
    df = get_students()
    sid = int(df["student_id"].max()) + 1
    row = pd.DataFrame([{"student_id": sid, "name": name, "roll_no": roll, "source": "enrolled"}])
    pd.concat([df, row], ignore_index=True).to_csv(STUDENTS_CSV, index=False)
    return sid


def save_enroll_faces(sid, faces_gray):
    d = os.path.join(ENROLL_DIR, str(sid))
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(faces_gray):
        cv2.imwrite(os.path.join(d, f"{i}.png"), cv2.resize(f, (FACE, FACE)))


# ------------------------------------------------------------------ dataset
def _synthetic_faces(n_people=40, per=12, seed=7):
    """Offline fallback: har person ke liye alag 'cartoon' face generate."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for p in range(n_people):
        prm = dict(
            fw=int(rng.integers(18, 26)), fh=int(rng.integers(24, 30)),
            tone=int(rng.integers(110, 210)), eg=int(rng.integers(7, 13)),
            ey=int(rng.integers(-8, -2)), es=int(rng.integers(2, 5)),
            mw=int(rng.integers(5, 11)), my=int(rng.integers(8, 14)),
            nl=int(rng.integers(4, 9)), bg=int(rng.integers(20, 70)),
        )
        for _ in range(per):
            img = np.full((FACE, FACE), prm["bg"], np.uint8)
            cx = 32 + int(rng.integers(-2, 3))
            cy = 32 + int(rng.integers(-2, 3))
            cv2.ellipse(img, (cx, cy), (prm["fw"], prm["fh"]), 0, 0, 360, prm["tone"], -1)
            for sx in (-1, 1):
                ex = cx + sx * (prm["eg"] // 2 + 2)
                cv2.circle(img, (ex, cy + prm["ey"]), prm["es"], 30, -1)
                cv2.line(img, (ex - 3, cy + prm["ey"] - 5), (ex + 3, cy + prm["ey"] - 5), 20, 1)
            cv2.line(img, (cx, cy), (cx, cy + prm["nl"]), max(prm["tone"] - 40, 0), 1)
            cv2.ellipse(img, (cx, cy + prm["my"]), (prm["mw"], 2), 0, 0, 180, 40, 1)
            img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
            X.append(cv2.GaussianBlur(img, (3, 3), 0))
            y.append(p)
    return np.array(X), np.array(y)


def load_base_faces():
    try:
        from sklearn.datasets import fetch_olivetti_faces
        d = fetch_olivetti_faces(data_home=os.path.join(DATA, "sk_data"), shuffle=False)
        return (d.images * 255).astype(np.uint8), d.target.astype(int), "Olivetti faces (400 images, 40 people)"
    except Exception:
        X, y = _synthetic_faces()
        return X, y, "Synthetic faces (offline fallback)"


_BASE = {}


def base_faces():
    if "d" not in _BASE:
        _BASE["d"] = load_base_faces()
    return _BASE["d"]


def load_enrolled():
    X, y = [], []
    for sid in os.listdir(ENROLL_DIR):
        d = os.path.join(ENROLL_DIR, sid)
        if not (sid.isdigit() and os.path.isdir(d)):
            continue
        for f in os.listdir(d):
            im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                X.append(cv2.resize(im, (FACE, FACE)))
                y.append(int(sid))
    return X, y


# ------------------------------------------------------------------ features
def prep(gray):
    g = cv2.resize(gray, (FACE, FACE), interpolation=cv2.INTER_AREA)
    g = cv2.equalizeHist(g)
    return g.astype("float32").ravel() / 255.0


def augment(img, rng, n=4):
    out = []
    for _ in range(n):
        a = img.copy()
        if rng.random() < 0.5:
            a = cv2.flip(a, 1)
        M = cv2.getRotationMatrix2D((FACE / 2, FACE / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.08))
        M[:, 2] += rng.uniform(-2, 2, 2)
        a = cv2.warpAffine(a, M, (FACE, FACE), borderMode=cv2.BORDER_REPLICATE)
        a = a.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
        a = a + rng.normal(0, 4, a.shape)
        out.append(np.clip(a, 0, 255).astype(np.uint8))
    return out


# ------------------------------------------------------------------ training
def train(progress=None):
    say = progress or (lambda p, m: None)
    rng = np.random.default_rng(42)

    say(0.05, "Dataset load ho raha hai...")
    Xb, yb, src = base_faces()
    Xe, ye = load_enrolled()
    X = list(Xb) + Xe
    y = np.array(list(yb) + ye)
    idx = np.arange(len(X))

    say(0.20, "Train / test split...")
    strat = y if pd.Series(y).value_counts().min() >= 2 else None
    tr, te = train_test_split(idx, test_size=0.25, random_state=42, stratify=strat)

    def build(ids, aug):
        A, L = [], []
        for i in ids:
            A.append(prep(X[i]))
            L.append(y[i])
            for a in augment(X[i], rng, aug):
                A.append(prep(a))
                L.append(y[i])
        return np.array(A), np.array(L)

    def make(n_samples):
        return make_pipeline(
            PCA(n_components=min(80, n_samples - 1), whiten=True, svd_solver="randomized", random_state=42),
            LogisticRegression(C=5, max_iter=3000),
        )

    say(0.35, "Augmentation (flip / rotate / brightness / noise)...")
    Xtr, ytr = build(tr, 4)
    Xte, yte = build(te, 0)

    say(0.50, "Eigenfaces (PCA) + SVM train ho raha hai...")
    m = make(len(Xtr)).fit(Xtr, ytr)
    acc = float(accuracy_score(yte, m.predict(Xte)))

    say(0.75, "Final model poore data par train...")
    Xall, yall = build(idx, 4)
    final = make(len(Xall)).fit(Xall, yall)

    meta = dict(
        accuracy=round(acc, 4),
        n_samples=int(len(Xall)),
        n_classes=int(len(set(yall.tolist()))),
        source=src,
        trained_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    joblib.dump({"model": final, **meta}, MODEL_PATH)
    say(1.0, f"Done! Test accuracy {acc * 100:.1f}%")
    return meta


_M = {"t": None, "b": None}


def model_exists():
    return os.path.exists(MODEL_PATH)


def load_model():
    if not model_exists():
        return None
    t = os.path.getmtime(MODEL_PATH)
    if _M["t"] != t:
        _M["b"] = joblib.load(MODEL_PATH)
        _M["t"] = t
    return _M["b"]


# ------------------------------------------------------------------ detection / recognition
_CASC = {}


def detect_faces(bgr):
    if "c" not in _CASC:
        _CASC["c"] = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    faces = _CASC["c"].detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
    return [tuple(int(v) for v in f) for f in faces]


def recognize(gray_face, threshold, names):
    b = load_model()
    if b is None:
        return None, "Unknown", 0.0
    model = b["model"]
    p = model.predict_proba(prep(gray_face)[None, :])[0]
    k = int(np.argmax(p))
    conf = float(p[k])
    sid = int(model.classes_[k])
    if conf < threshold:
        return None, "Unknown", conf
    return sid, names.get(sid, f"ID {sid}"), conf


def read_upload(data, max_side=1280):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    return bgr


def analyze(bgr, threshold=0.2, mark_attendance=True, method="upload", detect=True):
    """Image me faces dhoondo -> pehchano -> attendance mark -> annotated image."""
    names = dict(zip(get_students()["student_id"], get_students()["name"]))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    boxes = detect_faces(bgr) if detect else []
    fallback = False
    if not boxes:
        s = min(h, w)
        boxes = [((w - s) // 2, (h - s) // 2, s, s)]
        fallback = detect  # sirf tab warning jab detection chali thi aur fail hui
    out = bgr.copy()
    fs = max(0.5, min(1.2, w / 900))
    results = []
    for (x, y, bw, bh) in boxes:
        sid, name, conf = recognize(gray[y:y + bh, x:x + bw], threshold, names)
        new = False
        if sid is not None and mark_attendance:
            new = mark(sid, name, conf, method)
        col = BGR_ACCENT if sid is not None else BGR_BROWN
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 3)
        label = f"{name} {conf * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ty = max(y, th + 12)
        cv2.rectangle(out, (x, ty - th - 12), (x + tw + 12, ty), col, -1)
        cv2.putText(out, label, (x + 6, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, BGR_CREAM, 2, cv2.LINE_AA)
        results.append(dict(student_id=sid, name=name, confidence=conf, new=new))
    return out, results, fallback


def faces_of(sid):
    X, y, _ = base_faces()
    imgs = [X[i] for i in np.where(y == sid)[0]]
    d = os.path.join(ENROLL_DIR, str(sid))
    if os.path.isdir(d):
        for f in os.listdir(d):
            im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                imgs.append(cv2.resize(im, (FACE, FACE)))
    return imgs


def demo_capture(sid):
    """Camera nahi hai? Training photo ko noise/rotation/brightness se 'live capture' jaisa banao."""
    rng = np.random.default_rng()
    imgs = faces_of(sid)
    img = augment(imgs[int(rng.integers(len(imgs)))], rng, 1)[0]
    big = cv2.resize(img, (320, 320), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


# ------------------------------------------------------------------ attendance DB
@contextlib.contextmanager
def _db():
    os.makedirs(DATA, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with _db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS attendance(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER, name TEXT, date TEXT, time TEXT,
                confidence REAL, method TEXT,
                UNIQUE(student_id, date))"""
        )


def mark(sid, name, conf, method="live"):
    now = dt.datetime.now()
    try:
        with _db() as c:
            c.execute(
                "INSERT INTO attendance(student_id,name,date,time,confidence,method) VALUES(?,?,?,?,?,?)",
                (int(sid), name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), float(conf), method),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def attendance_df():
    init_db()
    with _db() as c:
        return pd.read_sql_query("SELECT * FROM attendance ORDER BY date DESC, time DESC", c)


def seed_demo_history(days=30):
    init_db()
    rng = np.random.default_rng(11)
    stu = get_students()
    rates = {int(s): rng.uniform(0.6, 0.97) for s in stu["student_id"]}
    today = dt.date.today()
    rows = []
    for d in range(days, 0, -1):
        day = today - dt.timedelta(days=d)
        if day.weekday() == 6:  # Sunday off
            continue
        for _, s in stu.iterrows():
            if rng.random() < rates[int(s["student_id"])]:
                t = dt.time(int(rng.integers(8, 10)), int(rng.integers(0, 60)), int(rng.integers(0, 60)))
                rows.append((int(s["student_id"]), s["name"], day.isoformat(), t.strftime("%H:%M:%S"),
                             float(rng.uniform(0.45, 0.98)), "seed"))
    with _db() as c:
        c.executemany(
            "INSERT OR IGNORE INTO attendance(student_id,name,date,time,confidence,method) VALUES(?,?,?,?,?,?)", rows
        )
    return len(rows)


def clear_attendance():
    init_db()
    with _db() as c:
        c.execute("DELETE FROM attendance")
