# app.py (FINAL - SCOPES C, strict: no defaults, no error.html)
import os
# allow HTTP (ONLY for local development)
os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

import datetime
import sqlite3
from flask import Flask, redirect, url_for, session, request, render_template, g
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
import joblib

# ========== CONFIG ==========
APP_SECRET = "change_this_secret_for_production"
GOOGLE_CLIENT_ID = "1014063025645-i3993fis0iof6nv73h33o9lh14smia3d.apps.googleusercontent.com"
GOOGLE_CLIENT_SECRET = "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"
REDIRECT_URI = "http://127.0.0.1:5000/callback"

# SCOPES C: minimal and matched to your proposal features
SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/fitness.sleep.read",
    "https://www.googleapis.com/auth/fitness.activity.read",
    "https://www.googleapis.com/auth/fitness.heart_rate.read",
    "https://www.googleapis.com/auth/fitness.body.read"
]

DB_PATH = "predictions.db"
MODEL_PATH = "model/random_forest_model.pkl"
LABEL_ENCODER_PATH = "model/label_encoder.pkl"

app = Flask(__name__)
app.secret_key = APP_SECRET

# ========== Load model (must exist) ==========
model = None
label_encoder = None
if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_ENCODER_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
    except Exception as e:
        print("Failed to load model/encoder:", e)
else:
    print("Model or label encoder missing. Prediction will be disabled until model files are placed in model/")

# ========== DB helpers ==========
def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
    return db

def init_db():
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            sleep_hours REAL,
            sleep_quality REAL,
            pal INTEGER,
            stress INTEGER,
            heart_rate INTEGER,
            steps INTEGER,
            bmi_category TEXT,
            prediction TEXT
        )
    """)
    db.commit()

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()

# ========== Feature helpers ==========
def calculate_sleep_quality_from_stages(stages):
    # stages = {"deep": minutes, "rem": minutes, "light": minutes, "awake": minutes}
    deep = stages.get("deep", 0)
    rem = stages.get("rem", 0)
    total = sum(stages.values())
    if total == 0:
        return None
    return round(((deep + rem) / total) * 100, 2)

def calculate_pal_from_steps(steps):
    if steps is None:
        return None
    try:
        s = int(steps)
    except Exception:
        return None
    if s < 2000:
        return 20
    elif s < 5000:
        return 40
    elif s < 7500:
        return 55
    elif s < 10000:
        return 75
    else:
        return 90

def calculate_bmi_category_from_values(weight_kg, height_m):
    try:
        if weight_kg is None or height_m is None:
            return None
        weight = float(weight_kg)
        height = float(height_m)
        if height <= 0:
            return None
        bmi = weight / (height * height)
        if bmi < 18.5:
            return "Underweight"
        elif bmi < 25:
            return "Normal"
        else:
            return "Overweight"
    except Exception:
        return None

def average(values):
    if not values:
        return None
    try:
        return int(sum(values) / len(values))
    except Exception:
        return None

def calculate_stress_from_hr(hr_value):
    # Simple physiological rule: map HR to stress scale 1..10
    if hr_value is None:
        return None
    try:
        hr = float(hr_value)
    except Exception:
        return None
    if hr < 70:
        return 2
    elif hr < 90:
        return 5
    else:
        return 8

# ========== Google Fit helpers ==========
def get_googlefit_service():
    if "token" not in session:
        return None
    credentials = Credentials(
        token=session["token"],
        refresh_token=session.get("refresh_token"),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        scopes=SCOPES
    )
    return build("fitness", "v1", credentials=credentials)

def get_dataset_for_range(service, data_source_id, start_ms, end_ms):
    dataset_id = f"{start_ms}-{end_ms}"
    try:
        res = service.users().dataSources().datasets().get(
            userId="me", dataSourceId=data_source_id, datasetId=dataset_id
        ).execute()
        return res
    except Exception:
        return {"point": []}

def get_last_24h_sleep(service):
    now = datetime.datetime.utcnow()
    start_time = int((now - datetime.timedelta(days=1)).timestamp() * 1000)
    end_time = int(now.timestamp() * 1000)
    ds_id = "derived:com.google.sleep.segment:com.google.android.gms:merged"
    data = get_dataset_for_range(service, ds_id, start_time, end_time)
    if not data.get("point"):
        return None
    total_mins = 0.0
    stages = {"deep": 0, "rem": 0, "light": 0, "awake": 0}
    for p in data.get("point", []):
        try:
            start = int(p["startTimeNanos"]) / 1e6
            end = int(p["endTimeNanos"]) / 1e6
            mins = (end - start) / 60000.0
            stage = p["value"][0]["intVal"]
            if stage == 1:
                stages["awake"] += mins
            elif stage == 2:
                stages["light"] += mins
            elif stage == 3:
                stages["deep"] += mins
            elif stage == 4:
                stages["rem"] += mins
            total_mins += mins
        except Exception:
            continue
    hours = round(total_mins / 60.0, 2)
    quality = calculate_sleep_quality_from_stages(stages)
    if quality is None:
        return None
    return {"sleep_hours": hours, "sleep_quality": quality, "stages": stages}

def get_last_24h_steps(service):
    now = datetime.datetime.utcnow()
    start_time = int((now - datetime.timedelta(days=1)).timestamp() * 1000)
    end_time = int(now.timestamp() * 1000)
    ds_id = "derived:com.google.step_count.delta:com.google.android.gms:estimated_steps"
    data = get_dataset_for_range(service, ds_id, start_time, end_time)
    total_steps = 0
    for p in data.get("point", []):
        try:
            v = p["value"][0]
            total_steps += int(v.get("intVal", v.get("fpVal", 0)))
        except Exception:
            continue
    if total_steps == 0:
        return None
    return total_steps

def get_last_24h_hr(service):
    now = datetime.datetime.utcnow()
    start_time = int((now - datetime.timedelta(days=1)).timestamp() * 1000)
    end_time = int(now.timestamp() * 1000)
    ds_id = "derived:com.google.heart_rate.bpm:com.google.android.gms:merge_heart_rate_bpm"
    data = get_dataset_for_range(service, ds_id, start_time, end_time)
    if not data.get("point"):
        return None
    vals = []
    for p in data.get("point", []):
        try:
            v = p["value"][0]
            if "fpVal" in v:
                vals.append(v["fpVal"])
            elif "intVal" in v:
                vals.append(v["intVal"])
        except Exception:
            continue
    avg = average(vals)
    return avg

def get_weight_and_height_if_available(service):
    now = datetime.datetime.utcnow()
    start_time = int((now - datetime.timedelta(days=90)).timestamp() * 1000)
    end_time = int(now.timestamp() * 1000)
    weight_ds = "derived:com.google.weight:com.google.android.gms:merged"
    height_ds = "derived:com.google.height:com.google.android.gms:merged"
    weight = None
    height = None
    w_data = get_dataset_for_range(service, weight_ds, start_time, end_time)
    for p in w_data.get("point", []):
        try:
            v = p["value"][0]
            if "fpVal" in v:
                weight = v["fpVal"]
            elif "intVal" in v:
                weight = v["intVal"]
            break
        except Exception:
            continue
    h_data = get_dataset_for_range(service, height_ds, start_time, end_time)
    for p in h_data.get("point", []):
        try:
            v = p["value"][0]
            if "fpVal" in v:
                height = v["fpVal"]
            elif "intVal" in v:
                height = v["intVal"]
            break
        except Exception:
            continue
    if height and height > 3:
        height = height / 100.0
    return weight, height

def get_last_24h_sleep(service):
    # Uses Sessions API (compatible with all Android devices)
    now = datetime.datetime.utcnow()
    start_time = (now - datetime.timedelta(days=1)).isoformat("T") + "Z"
    end_time = now.isoformat("T") + "Z"

    try:
        sessions = service.users().sessions().list(
            userId="me",
            startTime=start_time,
            endTime=end_time
        ).execute()
    except Exception as e:
        print("Sleep Session Error:", e)
        return None

    if "session" not in sessions:
        return None

    total_minutes = 0

    for s in sessions["session"]:
        # activityType == 72 → sleep
        if s.get("activityType") == 72:
            try:
                start_ms = int(s["startTimeMillis"]) / 1000
                end_ms = int(s["endTimeMillis"]) / 1000
                diff_min = (end_ms - start_ms) / 60
                total_minutes += diff_min
            except:
                continue

    if total_minutes == 0:
        return None

    sleep_hours = round(total_minutes / 60, 2)

    # simple sleep quality scoring
    sleep_quality = round((sleep_hours / 8) * 100, 2)
    if sleep_quality > 100:
        sleep_quality = 100

    return {
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality
    }

# ========== Routes ==========
@app.route("/")
def index():
    # simple login page with a single login button
    return render_template("login.html")

@app.route("/authorize")
def authorize():
    flow = Flow.from_client_config(
        {
            "web": {
                "client_id": GOOGLE_CLIENT_ID,
                "project_id": "sleepdisorder",
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
                "client_secret": GOOGLE_CLIENT_SECRET
            }
        },
        scopes=SCOPES,
        redirect_uri=REDIRECT_URI
    )
    auth_url, state = flow.authorization_url(prompt="consent", include_granted_scopes="true")
    session["state"] = state
    return redirect(auth_url)

@app.route("/callback")
def callback():
    state = session.get("state")
    if state is None:
        return ("Error: session state missing. Please start login again.", 400)
    flow = Flow.from_client_config(
        {
            "web": {
                "client_id": GOOGLE_CLIENT_ID,
                "project_id": "sleepdisorder",
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
                "client_secret": GOOGLE_CLIENT_SECRET
            }
        },
        scopes=SCOPES,
        state=state,
        redirect_uri=REDIRECT_URI
    )
    try:
        flow.fetch_token(authorization_response=request.url)
    except Exception as e:
        # show simple error text (no template)
        return (f"<h2>Data Fetch Error</h2><p>Failed to fetch token: {e}</p>"
                "<p>Make sure you removed previous app permissions in your Google Account before trying again.</p>"
                "<a href='/'>Back to Login</a>"), 400
    creds = flow.credentials
    session["token"] = creds.token
    session["refresh_token"] = creds.refresh_token
    return redirect(url_for("dashboard"))

@app.route("/dashboard")
def dashboard():
    init_db()
    service = get_googlefit_service()
    if service is None:
        return ("<h2>Not authenticated</h2><p>Please login with Google to continue.</p>"
                "<a href='/'>Back to Login</a>"), 401

    # Fetch required items strictly
    sleep_data = get_last_24h_sleep(service)
    if sleep_data is None:
        return ("<h2>Data Fetch Error</h2>"
                "<p>Sleep data not found in Google Fit for the last 24 hours. Ensure your device syncs sleep to Google Fit.</p>"
                "<a href='/'>Back to Login</a>"), 400

    steps = get_last_24h_steps(service)
    if steps is None:
        return ("<h2>Data Fetch Error</h2>"
                "<p>Daily steps data not found in Google Fit for the last 24 hours. Ensure your device syncs steps to Google Fit.</p>"
                "<a href='/'>Back to Login</a>"), 400

    heart_rate = get_last_24h_hr(service)
    if heart_rate is None:
        return ("<h2>Data Fetch Error</h2>"
                "<p>Heart rate data not found in Google Fit for the last 24 hours. Ensure your device syncs heart rate to Google Fit.</p>"
                "<a href='/'>Back to Login</a>"), 400

    weight, height = get_weight_and_height_if_available(service)
    if weight is None or height is None:
        return ("<h2>Data Fetch Error</h2>"
                "<p>Weight/Height (BMI) data not found in Google Fit. Ensure your device or Google Fit has body measurements synced.</p>"
                "<a href='/'>Back to Login</a>"), 400

    # Derived features (no defaults)
    sleep_hours = sleep_data["sleep_hours"]
    sleep_quality = sleep_data["sleep_quality"]
    pal = calculate_pal_from_steps(steps)
    if pal is None:
        return ("<h2>Data Fetch Error</h2><p>Failed to compute PAL from steps.</p><a href='/'>Back to Login</a>"), 400

    stress_level = calculate_stress_from_hr(heart_rate)
    if stress_level is None:
        return ("<h2>Data Fetch Error</h2><p>Failed to compute stress from heart rate.</p><a href='/'>Back to Login</a>"), 400

    bmi_category = calculate_bmi_category_from_values(weight, height)
    if bmi_category is None:
        return ("<h2>Data Fetch Error</h2><p>Failed to compute BMI from weight/height.</p><a href='/'>Back to Login</a>"), 400

    # Build feature vector in exact order expected by model pipeline
    features = [sleep_hours, sleep_quality, pal, stress_level, heart_rate, steps, bmi_category]

    # Ensure model exists
    if model is None or label_encoder is None:
        return ("<h2>Model Not Found</h2><p>random_forest_model.pkl or label_encoder.pkl not found in model/ folder.</p>"
                "<p>Add the model files then restart the server.</p>"), 500
    try:
        pred = model.predict([features])
        prediction = label_encoder.inverse_transform(pred)[0]
    except Exception as e:
        return (f"<h2>Model Prediction Error</h2><p>{e}</p><a href='/'>Back to Login</a>"), 500

    # Save to DB
    db = get_db()
    db.execute("""
        INSERT INTO predictions (timestamp, sleep_hours, sleep_quality, pal, stress, heart_rate, steps, bmi_category, prediction)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (datetime.datetime.utcnow().isoformat(), sleep_hours, sleep_quality, pal, stress_level, heart_rate, steps, bmi_category, prediction))
    db.commit()

    # Weekly sleep for chart
    labels, weekly_sleep = get_weekly_sleep(service)

    # Pie chart data from DB
    cur = db.execute("SELECT prediction, COUNT(*) AS cnt FROM predictions GROUP BY prediction")
    rows = cur.fetchall()
    pie_labels = [r["prediction"] for r in rows]
    pie_values = [r["cnt"] for r in rows]

    # Render dashboard (expects templates/dashboard.html and static/style.css exist)
    return render_template("dashboard.html",
                           sleep_hours=sleep_hours,
                           sleep_quality=sleep_quality,
                           steps=steps,
                           heart_rate=heart_rate,
                           stress=stress_level,
                           pal=pal,
                           bmi=bmi_category,
                           prediction=prediction,
                           labels=labels,
                           weekly_sleep=weekly_sleep,
                           pie_labels=pie_labels,
                           pie_values=pie_values)

@app.route("/update_data", methods=["POST"])
def update_data():
    # simply redirect to dashboard which will re-fetch data
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    with app.app_context():
        init_db()
    app.run(debug=False)
