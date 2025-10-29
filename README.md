# Smart Attendance System (SAS)

## 📝 Overview

This project is an automated attendance system that uses real-time face recognition and liveness detection (eye-blinking) to accurately and securely track student presence. It aims to solve the inefficiencies and vulnerabilities of traditional manual attendance methods in academic settings.

## ✨ Key Features

* **Real-Time Face Recognition:** Identifies registered students via webcam.
* **Liveness Detection:** Uses eye-blink detection (EAR) to prevent spoofing with photos/videos.
* **Schedule Aware:** Marks attendance only during predefined lecture time windows (10 min before to 5 min after start).
* **Secure Admin Dashboard:** Web interface (Flask) for managing students (CRUD), viewing stats, and generating reports.
* **Automated Email Alerts:** Notifies students (3 consecutive absences) and parents (5 consecutive absences) automatically.
* **Report Generation:** Admins can generate lecture-specific reports and export them to CSV.

## 🛠️ Technology Stack

* **Backend:** Python, Flask
* **Database:** MongoDB
* **Computer Vision:** OpenCV
* **Face Recognition/Liveness:** `face_recognition`, `scipy`
* **Frontend:** HTML, CSS, JavaScript, Bootstrap
* **Notifications:** Flask-Mail
* **Environment:** `python-dotenv`

## 🚀 Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/parmar-gauravrobot/SmartAttendaceSystemUsingFaceRecognition.git
    cd SmartAttendaceSystemUsingFaceRecognition
    ```
2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: You might need to create a `requirements.txt` file first using `pip freeze > requirements.txt`)*
4.  **Set up `.env` file:** Create a `.env` file in the root directory with your `MONGO_URI`, `SECRET_KEY`, `ADMIN_USERNAME`, `ADMIN_HASHED_PASSWORD`, and `MAIL_` configurations.
5.  **Run the application:**
    ```bash
    python app.py
    ```

##  kullanım Usage

1.  Access the admin dashboard via your browser (usually `http://127.0.0.1:5000/login`).
2.  Log in using the admin credentials.
3.  Register new students, including capturing facial images.
4.  Ensure the schedule is correctly configured in the MongoDB `schedule` collection.
5.  Access the main attendance page (`http://127.0.0.1:5000/`) to start the real-time recognition.

