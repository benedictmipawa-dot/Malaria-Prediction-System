# app.py - Malaria risk prediction app (Flask)
#
# Page flow: Home -> Login/Register -> Welcome -> Form -> Result

import io
import os
import re
import secrets
from datetime import datetime
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from fpdf import FPDF
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, send_file, flash,
)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
# Set a stable SECRET_KEY in the deployment environment. The fallback is for local use.
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(
        os.environ.get("FLASK_ENV") == "production"
        or os.environ.get("RENDER") == "true"
    ),
)

# ---------- Database setup ----------
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"   # one file: users.db
db = SQLAlchemy(app)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)   # stores the HASHED password


with app.app_context():
    db.create_all()   # creates users.db and the User table if they don't exist yet


# ---------- Login required decorator ----------
# Put @login_required above any route that should only work when logged in.
def login_required(view_function):
    @wraps(view_function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view_function(*args, **kwargs)
    return wrapper


# ---------- 1. Load the saved model and scaler when prediction is requested ----------
# The model files are not included in the supplied project ZIP. Loading them lazily
# allows public pages and account registration/login to work without those files.
MODEL_PATH = BASE_DIR / "malaria_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

model = None
scaler = None
features = []
needs_scaling = False
uses_location = False
locations = ["Amazon Basin"]


def load_prediction_artifacts():
    """Load model/scaler once and prepare the exact feature order used in training."""
    global model, scaler, features, needs_scaling, uses_location, locations

    if model is not None and scaler is not None:
        return

    missing_files = [path.name for path in (MODEL_PATH, SCALER_PATH) if not path.is_file()]
    if missing_files:
        missing = " and ".join(missing_files)
        raise FileNotFoundError(
            f"Prediction model files are missing: {missing}. "
            "Add both files beside app.py to enable predictions."
        )

    loaded_model = joblib.load(MODEL_PATH)
    loaded_scaler = joblib.load(SCALER_PATH)
    if not hasattr(loaded_scaler, "feature_names_in_"):
        raise RuntimeError(
            "The saved scaler does not contain feature_names_in_. "
            "Please use the scaler saved with the trained model."
        )

    model = loaded_model
    scaler = loaded_scaler
    features = list(scaler.feature_names_in_)

    # Logistic Regression and KNN were trained on scaled data. Tree models were not.
    needs_scaling = model.__class__.__name__ in ("LogisticRegression", "KNeighborsClassifier")

    # Training used drop_first=True, so Amazon Basin is the left-out location.
    uses_location = any(column.startswith("location_") for column in features)
    locations = ["Amazon Basin"] + [
        column.replace("location_", "")
        for column in features if column.startswith("location_")
    ]

# Questions answered with Yes / No (we turn them into 1 / 0)
yes_no_fields = [
    "pregnant", "travel_history_endemic_area", "bed_net_use", "irs_spraying",
    "fever", "chills_rigors", "headache", "night_sweats", "nausea_vomiting",
    "diarrhea", "cough", "abdominal_pain", "altered_consciousness", "seizures",
]


@app.context_processor
def send_to_templates():
    # Makes these values available in every HTML template
    return {
        "uses_location": uses_location,
        "locations": locations,
        "logged_in": "user_id" in session,
    }


# Turns field names like "fever" into readable labels for the PDF report
LABELS = {
    "age": "Age", "sex": "Sex", "location": "Location",
    "previous_malaria_episodes": "Previous malaria episodes",
    "pregnant": "Pregnancy status",
    "travel_history_endemic_area": "Travel history to endemic area",
    "bed_net_use": "Bed-net use", "irs_spraying": "IRS spraying exposure",
    "fever": "Fever", "chills_rigors": "Chills rigors", "headache": "Headache",
    "night_sweats": "Night sweats", "nausea_vomiting": "Nausea vomiting",
    "diarrhea": "Diarrhea", "cough": "Cough", "abdominal_pain": "Abdominal pain",
    "altered_consciousness": "Altered consciousness", "seizures": "Seizures",
}


def build_pdf(data):
    """Builds a one-page PDF report from the last prediction. Returns raw PDF bytes."""
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Malaria Prediction Report", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Patient: {data['username']}", ln=True)
    pdf.cell(0, 8, f"Date: {data['date']}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, f"Result: {data['result']}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Estimated malaria risk: {data['probability']}%", ln=True)
    pdf.multi_cell(0, 7, data["advice"])
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, "Patient Answers", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for label, value in data["answers"]:
        pdf.cell(0, 7, f"{label}: {value}", ln=True)

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 6, "This report is a screening estimate, not a medical diagnosis.")

    return bytes(pdf.output())


# ---------- 3. Home / Login / Register / Logout ----------
@app.route("/")
def home():
    return render_template("home.html")   # public marketing page, no login needed


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validate on the server; browser-side attributes are only a convenience.
        if not username or not password or not confirm_password:
            flash("Please complete every registration field.", "error")
            return render_template("register.html", username=username), 400

        if not re.fullmatch(r"[A-Za-z0-9_]{3,20}", username):
            flash(
                "Username must be 3–20 characters and use only letters, numbers, or underscores.",
                "error",
            )
            return render_template("register.html", username=username), 400

        if len(password) < 8 or len(password) > 128:
            flash("Password must contain between 8 and 128 characters.", "error")
            return render_template("register.html", username=username), 400

        if not re.search(r"[A-Z]", password) or not re.search(r"[a-z]", password) or not re.search(r"[0-9]", password):
            flash("Use at least one uppercase letter, one lowercase letter, and one number.", "error")
            return render_template("register.html", username=username), 400

        if password != confirm_password:
            flash("Passwords do not match. Please try again.", "error")
            return render_template("register.html", username=username), 400

        existing_user = User.query.filter(
            db.func.lower(User.username) == username.lower()
        ).first()
        if existing_user:
            flash("That username is already registered. Please choose another one.", "error")
            return render_template("register.html", username=username), 409

        # Never save the plain password -- only the hashed version.
        new_user = User(username=username, password=generate_password_hash(password))
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! You can now sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Enter both your username and password.", "error")
            return render_template("login.html", username=username), 400

        if len(username) > 50:
            flash("Invalid username or password.", "error")
            return render_template("login.html"), 400

        user = User.query.filter(
            db.func.lower(User.username) == username.lower()
        ).first()

        if not user:
            flash("Account does not exist. Please register first.", "error")
            return render_template("login.html", username=username), 401

        if not check_password_hash(user.password, password):
            flash("Incorrect password. Please try again.", "error")
            return render_template("login.html", username=username), 401

        # Clear any old session data before creating the authenticated session.
        session.clear()
        session["user_id"] = user.id
        session["username"] = user.username
        flash("Login successful. Welcome back!", "success")
        return redirect(url_for("welcome"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("home"))


# ---------- 4. Pages ----------
@app.route("/welcome")
@login_required
def welcome():
    return render_template("welcome.html")


@app.route("/predict_form")
@login_required
def predict_form():
    try:
        load_prediction_artifacts()
    except Exception as error:
        app.logger.exception("Prediction setup is incomplete: %s", error)
        return render_template(
            "form.html",
            error="The prediction model is not ready yet. Check that malaria_model02.pkl and scaler02.pkl are beside app.py and were saved correctly.",
        ), 503
    return render_template("form.html")


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        load_prediction_artifacts()
    except Exception as error:
        app.logger.exception("Prediction setup is incomplete: %s", error)
        flash(
            "Prediction is currently unavailable because the trained model files have not been added.",
            "error",
        )
        return redirect(url_for("welcome"))

    form = request.form

    # Read and check the answers; if anything is wrong, show the form again with a message
    try:
        age = float(form["age"])
        episodes = int(form["previous_malaria_episodes"])
        location = form.get("location")
        if not 0 <= age <= 100 or episodes < 0:
            raise ValueError
        if uses_location and location not in locations:
            raise ValueError

        # One patient = one row. The names must match the training columns.
        row = {
            "age": min(age, 80),                       # the model only saw ages 0-80
            "previous_malaria_episodes": min(episodes, 5),   # ...and 0-5 episodes
            "sex_M": 1 if form["sex"] == "Male" else 0,
        }
        for field in yes_no_fields:
            row[field] = 1 if form[field] == "Yes" else 0
        if row["sex_M"] == 1:
            row["pregnant"] = 0                        # pregnancy doesn't apply to males

        for loc in locations:                          # 1 for the chosen location, 0 for the rest
            row["location_" + loc] = 1 if location == loc else 0

    except (KeyError, ValueError):
        return render_template("form.html", error="Please fill in every field with valid values."), 400

    # ---------- 5. Predict ----------
    X = pd.DataFrame([row])[features]        # keep only the model's columns, in the right order
    if needs_scaling:
        X = scaler.transform(X)

    probability = model.predict_proba(X)[0][1] * 100     # chance of malaria, in %
    positive = probability >= 50

    if positive:
        result = "Higher risk of malaria"
        advice = "This is a screening estimate, not a diagnosis. Please get a malaria test at a health facility as soon as possible."
    else:
        result = "Lower risk of malaria"
        advice = "This does not rule out malaria. If you have a fever or feel unwell, please get tested."

    # Save this prediction so /download_report can turn it into a PDF afterwards.
    # We read from the raw form (not "row"), so the report shows "Yes"/"Male" etc,
    # not the 1s and 0s the model actually used.
    answers = [(LABELS[key], form[key]) for key in LABELS if key in form]
    session["last_report"] = {
        "username": session.get("username", "Guest"),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "result": result,
        "probability": round(probability, 2),
        "advice": advice,
        "answers": answers,
    }

    return render_template("result.html", result=result, probability=round(probability, 2),
                           positive=positive, advice=advice)


@app.route("/download_report")
@login_required
def download_report():
    data = session.get("last_report")
    if not data:
        return redirect(url_for("predict_form"))   # no prediction to show yet

    pdf_bytes = build_pdf(data)

    # ?download=1 forces a save-to-disk; without it, the PDF opens in the browser tab
    as_attachment = request.args.get("download") == "1"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=as_attachment,
        download_name="malaria_report.pdf",
    )


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
