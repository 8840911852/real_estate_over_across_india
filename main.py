from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import random
import re
import smtplib
from email.mime.text import MIMEText
import pandas as pd
from datetime import datetime
from difflib import get_close_matches
from predict import predict_price

app = FastAPI()

# ── EMAIL CONFIG ─────────────────────────────
EMAIL = "mauryavanshiymanish@gmail.com"
PASSWORD = "whpyohgnvvnwmmtx"

# ── LOCATION DATASET ─────────────────────────
CITIES = [
    "Delhi",
    "Noida",
    "Greater Noida",
    "Gurgaon",
    "Ghaziabad",
    "Faridabad",
    "Lucknow",
    "Kanpur",
    "Jaipur",
    "Mumbai",
    "Navi Mumbai",
    "Thane",
    "Pune",
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Ahmedabad",
    "Indore",
    "Bhopal",
    "Patna",
    "Varanasi",
    "Prayagraj",
    "Agra",
    "Meerut",
    "Dehradun",
    "Chandigarh",
    "Ludhiana",
    "Amritsar",
    "Surat"
]

# ── OTP STORAGE ─────────────────────────────
otp_store = {}
current_user = {"email": None}

def generate_otp():
    return str(random.randint(100000, 999999))

# ── EXCEL SAVE ─────────────────────────────
def save_to_excel(data_dict):
    file = "users.xlsx"
    df = pd.DataFrame([data_dict])

    try:
        if os.path.exists(file):
            old = pd.read_excel(file)
            df = pd.concat([old, df], ignore_index=True)

        df.to_excel(file, index=False)

    except Exception as e:
        print("❌ Excel Error:", e)

# ── EMAIL FUNCTION ──────────────────────────
def send_email_otp(receiver_email, otp):
    try:
        msg = MIMEText(f"""
Hello 👋,

Your OTP is: {otp}

Do not share this with anyone.
""")

        msg["Subject"] = "Login OTP"
        msg["From"] = EMAIL
        msg["To"] = receiver_email

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL, PASSWORD)
        server.sendmail(EMAIL, receiver_email, msg.as_string())
        server.quit()

        return True

    except Exception as e:
        print("❌ Email Error:", e)
        return False

# ── SMART LOCATION SUGGEST ───────────────────
@app.get("/api/location-suggest")
def location_suggest(q: str = Query(...)):
    q = q.strip().lower()

    if not q:
        return {"suggestions": []}

    starts = [city for city in CITIES if city.lower().startswith(q)]
    contains = [city for city in CITIES if q in city.lower() and city not in starts]

    suggestions = starts + contains

    if len(suggestions) < 5:
        close = get_close_matches(
            q,
            [city.lower() for city in CITIES],
            n=5,
            cutoff=0.5
        )

        for match in close:
            for city in CITIES:
                if city.lower() == match and city not in suggestions:
                    suggestions.append(city)

    return {"suggestions": suggestions[:5]}

# ── BEST LOCATION MATCH ──────────────────────
def get_best_location_match(location: str):
    location = location.strip().lower()

    # Exact match
    for city in CITIES:
        if city.lower() == location:
            return city

    # Similar match
    close = get_close_matches(
        location,
        [city.lower() for city in CITIES],
        n=1,
        cutoff=0.7
    )

    if close:
        for city in CITIES:
            if city.lower() == close[0]:
                return city

    return None

# ── SEND OTP ────────────────────────────────
@app.api_route("/send-otp", methods=["GET", "POST"])
def send_otp(email: str = Query(...)):

    if not re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email):
        return {"success": False, "msg": "Invalid Email"}

    otp = generate_otp()
    otp_store[email] = otp

    print(f"🔐 OTP for {email}: {otp}")

    if send_email_otp(email, otp):
        return {"success": True, "msg": "OTP sent"}
    else:
        return {"success": False, "msg": "Email failed"}

# ── VERIFY OTP ──────────────────────────────
@app.api_route("/verify-otp", methods=["GET", "POST"])
def verify_otp(email: str = Query(...), otp: str = Query(...)):

    if otp_store.get(email) == otp:
        current_user["email"] = email

        save_to_excel({
            "email": email,
            "login_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        return {"success": True, "msg": "Login Successful"}

    return {"success": False, "msg": "Invalid OTP"}

# ── ML INPUT ────────────────────────────────
class HouseInput(BaseModel):
    location: str
    carpet_area: float
    super_area: float
    bathroom: int
    balcony: int
    car_parking: int
    status: str
    transaction: str
    furnishing: str
    facing: str

# ── PREDICTION API ───────────────────────────
@app.post("/api/predict")
async def predict(inp: HouseInput):
    matched_location = get_best_location_match(inp.location)

    if not matched_location:
        return {"success": False, "error": "Invalid Location"}

    try:
        data = inp.dict()
        data["location"] = matched_location

        price = predict_price(data)

        save_to_excel({
            "email": current_user["email"],
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "location": matched_location,
            "carpet_area": inp.carpet_area,
            "super_area": inp.super_area,
            "bathroom": inp.bathroom,
            "balcony": inp.balcony,
            "car_parking": inp.car_parking,
            "status": inp.status,
            "transaction": inp.transaction,
            "furnishing": inp.furnishing,
            "facing": inp.facing,
            "predicted_price": price
        })

        return {
            "success": True,
            "price": round(price, 2),
            "matched_location": matched_location
        }

    except Exception as e:
        print("Prediction Error:", e)
        return {"success": False, "error": str(e)}

# ── ROUTES ──────────────────────────────────
@app.get("/")
def root():
    return FileResponse("static/login.html")

@app.get("/home")
def home():
    return FileResponse("static/index.html")

# ── STATIC ──────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")