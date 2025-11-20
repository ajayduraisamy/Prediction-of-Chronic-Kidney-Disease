from flask import Flask, jsonify, render_template, request, redirect, url_for, session, flash, Response
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import sqlite3
from datetime import datetime
import pandas as pd
import pickle

app = Flask(__name__)
app.secret_key = 'wverihdfuvuwi2482'

DB_PATH = "users.db"

# ============================
# DATABASE CONNECTION FUNCTION
# ============================
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ============================
# CREATE TABLE IF NOT EXISTS
# ============================
def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            number TEXT NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()  # initialize DB at app start

@app.context_processor
def inject_current_year():
    return {'current_year': datetime.now().year}




# ============================
# REGISTER
# ============================
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        number = request.form['number']
        password = request.form['password']

        hashed_password = generate_password_hash(password)

        conn = get_db_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                'INSERT INTO users (name, email, number, password) VALUES (?, ?, ?, ?)',
                (name, email, number, hashed_password)
            )
            conn.commit()
            flash('Registration successful. Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists.', 'danger')
        finally:
            conn.close()

    return render_template('register.html', title="Register")

# ============================
# LOGIN
# ============================
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE email = ?', (email,))
        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session['email'] = user["email"]
            session['name'] = user["name"]
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')

    return render_template('login.html', title="Login")

# ============================
# DASHBOARD 
# ============================

MODEL_PATH = "best_ckd_model.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except:
    raise FileNotFoundError(" best_ckd_model.pkl not found. Train model first!")
@app.route("/", methods=["GET", "POST"])
def dashboard():
    if 'email' not in session:
        flash('Please login.', 'warning')
        return redirect(url_for('login'))

    prediction_result = None

    if request.method == "POST":
        try:
            features = [
                float(request.form['age']),
                float(request.form['bp']),
                float(request.form['sg']),
                float(request.form['al']),
                float(request.form['su']),
                request.form['rbc'],
                request.form['pc'],
                request.form['pcc'],
                request.form['ba'],
                float(request.form['bgr']),
                float(request.form['bu']),
                float(request.form['sc']),
                float(request.form['sod']),
                float(request.form['pot']),
                float(request.form['hemo']),
                float(request.form['pcv']),
                float(request.form['wc']),
                float(request.form['rc']),
                request.form['htn'],
                request.form['dm'],
                request.form['cad'],
                request.form['appet'],
                request.form['pe'],
                request.form['ane']
            ]

            df = pd.DataFrame([features], columns=[
                "age_years", "blood_pressure_mm_hg", "specific_gravity", "albumin_level", "sugar_level",
                "red_blood_cells", "pus_cells", "pus_cell_clumps", "bacteria", "blood_glucose_random_mg_dl",
                "blood_urea_mg_dl", "serum_creatinine_mg_dl", "sodium_meq_l", "potassium_meq_l",
                "hemoglobin_g_per_dl", "packed_cell_volume_percent", "white_blood_cell_count_per_cumm",
                "red_blood_cell_count_millions_per_cmm", "hypertension", "diabetes_mellitus",
                "coronary_artery_disease", "appetite", "pedal_edema", "anemia"
            ])

            result = model.predict(df)[0]
            prediction_result = "🛑 CKD Affected! Please consult a doctor." if result == 1 else "Normal."

        except Exception as e:
            prediction_result = f"Error: {e}"

    return render_template("dashboard.html", result=prediction_result)


# ============================
# CONTACT PAGE
# ============================
@app.route('/contact')
def contact():
    if 'email' not in session:
        flash('Please login to view this page.', 'warning')
        return redirect(url_for('login'))
    return render_template('contact.html')

# ============================
# PROFILE PAGE
# ============================
@app.route('/profile')
def profile():
    if 'email' not in session:
        flash('Please login to view profile.', 'warning')
        return redirect(url_for('login'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email = ?", (session['email'],))
    user = cursor.fetchone()
    conn.close()

    if not user:
        flash("User not found.", "danger")
        return redirect(url_for('login'))

    return render_template('profile.html', user=user)

# ============================
# LOGOUT
# ============================
@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

# ============================
# RUN SERVER
# ============================
if __name__ == '__main__':
    app.run(debug=True)
