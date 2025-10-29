import json
import numpy as np
import os
from datetime import datetime, timedelta
from flask import Flask, render_template, Response, request, redirect, url_for, session, flash, jsonify
from flask_pymongo import PyMongo
from flask_bcrypt import Bcrypt
from dotenv import load_dotenv
import face_recognition
import cv2
from bson.objectid import ObjectId
from flask_mail import Mail, Message
import pytz
from scipy.spatial import distance as dist


load_dotenv()


app = Flask(__name__)
bcrypt = Bcrypt(app)


app.config["SECRET_KEY"] = os.getenv('SECRET_KEY')
app.config["MONGO_URI"] = os.getenv('MONGO_URI')
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"

mongo = PyMongo(app)


ADMIN_USERNAME = os.getenv('ADMIN_USERNAME')
ADMIN_HASHED_PASSWORD = os.getenv('ADMIN_HASHED_PASSWORD')


app.config['MAIL_SERVER'] = os.getenv('MAIL_SERVER')
app.config['MAIL_PORT'] = int(os.getenv('MAIL_PORT', 587))
app.config['MAIL_USE_TLS'] = os.getenv('MAIL_USE_TLS', 'True').lower() in ['true', 'on', '1']
app.config['MAIL_USERNAME'] = os.getenv('MAIL_USERNAME')
app.config['MAIL_PASSWORD'] = os.getenv('MAIL_PASSWORD')
mail = Mail(app)



KNOWN_ENCODINGS_CACHE = []
KNOWN_IDS_CACHE = []
KNOWN_NAMES_CACHE = {}  



def calculate_ear(eye):
    """Calculates the Eye Aspect Ratio (EAR) for a single eye."""
    
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def get_face_landmarks_and_ear(frame):
    """Finds face landmarks and calculates the average Eye Aspect Ratio."""
    face_landmarks_list = face_recognition.face_landmarks(frame)
    if not face_landmarks_list:
        return None, 0

    # For simplicity, we'll only process the first face found
    face_landmarks = face_landmarks_list[0]
    
    # Calculate EAR for both eyes and take the average
    left_eye = face_landmarks['left_eye']
    right_eye = face_landmarks['right_eye']
    left_ear = calculate_ear(left_eye)
    right_ear = calculate_ear(right_eye)
    
    avg_ear = (left_ear + right_ear) / 2.0
    return face_landmarks, avg_ear

def find_camera_index():
    """Scans for available cameras and returns the first working index."""
    for i in range(5):  
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"Camera found at index {i}")
            cap.release()
            return i
    return -1 

CAMERA_INDEX = find_camera_index()

def create_error_frame(message):
    """Creates a black image with an error message text."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
    text_x = (frame.shape[1] - text_size[0]) // 2
    text_y = (frame.shape[0] + text_size[1]) // 2
    cv2.putText(frame, message, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()


def load_known_faces_from_db():
    """Loads student data from MongoDB into in-memory caches for fast recognition."""
    global KNOWN_ENCODINGS_CACHE, KNOWN_IDS_CACHE, KNOWN_NAMES_CACHE
    
    KNOWN_ENCODINGS_CACHE.clear()
    KNOWN_IDS_CACHE.clear()
    KNOWN_NAMES_CACHE.clear()
    
    students = mongo.db.students.find({}, {"student_id": 1, "name": 1, "encodings": 1})
    
    for student in students:
        student_id = student['student_id']
        student_name = student.get('name', 'N/A')
        KNOWN_NAMES_CACHE[student_id] = student_name
        
        for encoding in student.get('encodings', []):
            KNOWN_ENCODINGS_CACHE.append(np.array(encoding))
            KNOWN_IDS_CACHE.append(student_id)
            
    print(f"Loaded {len(KNOWN_ENCODINGS_CACHE)} face encodings for {len(KNOWN_NAMES_CACHE)} students.")


def get_active_lecture():
    """
    Finds the active lecture by prioritizing any lecture that is open for marking
    over one that is simply ongoing. This ensures the system switches to the next
    lecture as soon as its attendance window opens.
    """
    TIMEZONE = pytz.timezone('Asia/Kolkata')
    now = datetime.now(TIMEZONE)
    current_day = now.strftime('%A')

    todays_lectures = mongo.db.schedule.find({"day_of_week": current_day})

    ongoing_match = None
    marking_open_match = None

    for schedule_entry in todays_lectures:
        start_time_naive = datetime.strptime(schedule_entry['start_time'], '%H:%M').replace(
            year=now.year, month=now.month, day=now.day
        )
        end_time_naive = datetime.strptime(schedule_entry['end_time'], '%H:%M').replace(
            year=now.year, month=now.month, day=now.day
        )
        
        start_time_obj = TIMEZONE.localize(start_time_naive)
        end_time_obj = TIMEZONE.localize(end_time_naive)

        attendance_window_start = start_time_obj - timedelta(minutes=10)
        attendance_window_end = start_time_obj + timedelta(minutes=5)
        
        if attendance_window_start <= now <= attendance_window_end:
            lecture_details = mongo.db.lectures.find_one({"_id": ObjectId(schedule_entry['lecture_id'])})
            if lecture_details:
                marking_open_match = (schedule_entry, lecture_details, "MARKING_OPEN")
                break 

        elif attendance_window_end < now <= end_time_obj:
            lecture_details = mongo.db.lectures.find_one({"_id": ObjectId(schedule_entry['lecture_id'])})
            if lecture_details:
                ongoing_match = (schedule_entry, lecture_details, "LECTURE_ONGOING_LATE")


    if marking_open_match:
        return marking_open_match
    
    if ongoing_match:
        return ongoing_match

    return None, None, None

@app.before_request
def initial_setup():
    """Load face encodings from the DB once per session."""
    if 'cache_loaded' not in session:
        load_known_faces_from_db()
        session['cache_loaded'] = True

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == ADMIN_USERNAME and ADMIN_HASHED_PASSWORD and bcrypt.check_password_hash(ADMIN_HASHED_PASSWORD, password):
            session['logged_in'] = True
            flash('Login successful!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid credentials.', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/lecture_status')
def lecture_status():
    """Returns the current lecture status as JSON."""
    # Corrected unpacking: capturing all three return values
    schedule, lecture, status = get_active_lecture()
    
    if schedule and lecture and status:
        return jsonify({
            "status": status,
            "lecture_name": lecture.get('lecture_name', 'N/A'),
            "start_time": schedule.get('start_time'),
            "end_time": schedule.get('end_time')
        })
    else:
        # Returning a default JSON response
        return jsonify({"status": "NO_LECTURE", "lecture_name": "N/A"})

@app.route('/admin_dashboard')
def admin_dashboard():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
        
    # --- START: Statistics Logic ---
    
    # 1. Get total number of students
    total_students = mongo.db.students.count_documents({})
    
    # 2. Get the number of lectures scheduled for today
    today_name = datetime.now().strftime('%A') # e.g., "Friday"
    lectures_today = mongo.db.schedule.count_documents({"day_of_week": today_name})
    
    # 3. Get the number of attendance records logged today
    start_of_day = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = start_of_day + timedelta(days=1)
    attendance_today = mongo.db.attendance.count_documents({
        "timestamp": {"$gte": start_of_day, "$lt": end_of_day}
    })
    
    # Bundle the stats into a dictionary
    stats = {
        "total_students": total_students,
        "lectures_today": lectures_today,
        "attendance_today": attendance_today
    }
    
    # --- END: Statistics Logic ---

    # Fetch the student list for the table
    students_cursor = mongo.db.students.find({})
    students_list = [
        {'student_id': s['student_id'], 'name': s.get('name', 'N/A'), 'encodings_count': len(s.get('encodings', []))}
        for s in students_cursor
    ]
    
    # Pass both the stats and the student list to the template
    return render_template('admin_dashboard.html', students=students_list, stats=stats)

@app.route('/register_student', methods=['POST'])
def register_student():
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    student_id = request.form.get('student_id')
    name = request.form.get('name')
    email = request.form.get('email')
    parent_email = request.form.get('parent_email')
    encodings_json = request.form.get('face_encodings')
    
    query_filter = {"student_id": student_id}
    if email:
        query_filter = {"$or": [{"student_id": student_id}, {"email": email}]}
    
    existing_student = mongo.db.students.find_one(query_filter)

    if existing_student:
        if existing_student.get('student_id') == student_id:
            flash(f'Error: Student ID "{student_id}" is already in use.', 'danger')
        elif existing_student.get('email') == email:
            flash(f'Error: Email "{email}" is already registered.', 'danger')
        return redirect(url_for('admin_dashboard'))
    
    try:
        encodings = json.loads(encodings_json)
        if not encodings:
            flash('No valid face encodings captured.', 'danger')
            return redirect(url_for('admin_dashboard'))

        student_document = {
            "student_id": student_id,
            "name": name,
            "email": email,
            "parent_email": parent_email,
            "encodings": encodings,
            "registration_date": datetime.now() # <-- NEW: Add the current date and time
        }
        mongo.db.students.insert_one(student_document)
        load_known_faces_from_db()
        
        flash(f'Student {name} registered successfully!', 'success')
        return redirect(url_for('admin_dashboard'))

    except Exception as e:
        flash(f'An error occurred: {e}', 'danger')
        return redirect(url_for('admin_dashboard'))


@app.route('/reports', methods=['GET', 'POST'])
def reports():
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    all_schedule_entries = list(mongo.db.schedule.find({}))
    for entry in all_schedule_entries:
        lecture_details = mongo.db.lectures.find_one({"_id": entry['lecture_id']})
        entry['lecture_name'] = lecture_details.get('lecture_name', 'N/A') if lecture_details else 'Unknown Lecture'

    report_data = None
    report_details = {}

    if request.method == 'POST':
        schedule_id = request.form.get('schedule_id')
        report_date_str = request.form.get('report_date')

        if not schedule_id or not report_date_str:
            flash('Please select both a class session and a date.', 'warning')
            return render_template('reports.html', schedule_entries=all_schedule_entries)


        schedule_entry = mongo.db.schedule.find_one({"_id": ObjectId(schedule_id)})

        if not schedule_entry:
            flash('Error: The selected class session was not found.', 'danger')
        else:
            lecture_details = mongo.db.lectures.find_one({"_id": schedule_entry['lecture_id']})
            report_details = {
                "lecture_name": lecture_details.get('lecture_name', 'N/A'),
                "date": report_date_str,
                "time": f"{schedule_entry['start_time']} - {schedule_entry['end_time']}"
            }

            all_students = list(mongo.db.students.find({}))
            report_data = []
            for student in all_students:
                attendance_record = mongo.db.attendance.find_one({
                    "student_id": student['student_id'],
                    "schedule_id": schedule_entry['_id']
                })
                
                report_data.append({
                    "student_id": student['student_id'],
                    "name": student.get('name', 'N/A'),
                    "status": "Present" if attendance_record else "Absent",
                    "timestamp": attendance_record['timestamp'].strftime('%I:%M:%S %p') if attendance_record else "N/A"
                })

    return render_template(
        'reports.html', 
        schedule_entries=all_schedule_entries, 
        report_data=report_data, 
        report_details=report_details
    )

def send_student_warning_email(student):
    """Sends a warning email to a student who has been absent."""
    if not student.get('email'):
        print(f"Cannot send email: No email address for student {student['name']}.")
        return

    try:
        msg = Message(
            subject="Attendance Warning",
            sender=("Smart Attendance System", app.config['MAIL_USERNAME']),
            recipients=[student['email']]
        )
        msg.body = f"Dear {student['name']},\n\nOur records show that you have been absent for your last three consecutive scheduled lectures. Please ensure you attend your upcoming classes.\n\nSincerely,\nThe University Administration"
        
        mail.send(msg)
        print(f"Sent student attendance warning email to {student['name']} ({student['email']}).")

    except Exception as e:
        print(f"Error sending email to {student['name']}: {e}")


def send_parent_warning_email(student):
    """Sends a warning email to a student's parent/guardian."""
    if not student.get('parent_email'):
        print(f"Cannot send parent warning: No parent email address for student {student['name']}.")
        return

    try:
        msg = Message(
            subject=f"Attendance Warning for {student['name']}",
            sender=("Smart Attendance System", app.config['MAIL_USERNAME']),
            recipients=[student['parent_email']]
        )
        msg.body = (f"Dear Parent/Guardian of {student['name']} ({student['student_id']}),\n\n"
                    f"Our records show that {student['name']} has been absent for the last five consecutive scheduled lectures. "
                    "Please contact the university administration to discuss this matter.\n\n"
                    "Sincerely,\nThe University Administration")
        
        mail.send(msg)
        print(f"Sent parent attendance warning for {student['name']} to {student['parent_email']}.")

    except Exception as e:
        print(f"Error sending parent email for {student['name']}: {e}")


def check_for_absenteeism():
    """
    Checks all students' attendance and sends warnings.
    - At 3+ absences, emails the student.
    - At 5+ absences, emails BOTH the student and the parent.
    """
    STUDENT_WARNING_THRESHOLD = 3
    PARENT_WARNING_THRESHOLD = 5
    
    all_students = list(mongo.db.students.find())
    if not all_students:
        return "No students registered."

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    now = datetime.now()
    current_day_index = now.weekday()
    current_time_str = now.strftime('%H:%M')
    
    warnings_sent = 0
    
    all_schedule_entries = sorted(
        list(mongo.db.schedule.find()),
        key=lambda x: (day_order.index(x['day_of_week']), x['start_time'])
    )

    if not all_schedule_entries:
        return "No lectures are scheduled."

    last_lecture_index = -1
    for i, lecture in enumerate(all_schedule_entries):
        lecture_day_index = day_order.index(lecture['day_of_week'])
        if lecture_day_index < current_day_index or \
           (lecture_day_index == current_day_index and lecture['end_time'] < current_time_str):
            last_lecture_index = i

    if last_lecture_index < PARENT_WARNING_THRESHOLD - 1:
        return f"Not enough past lectures to check for {PARENT_WARNING_THRESHOLD} consecutive absences."

    last_five_lectures = all_schedule_entries[last_lecture_index - (PARENT_WARNING_THRESHOLD - 1) : last_lecture_index + 1]
    
    for student in all_students:
        absences = 0
        for lecture in last_five_lectures:
            attendance_record = mongo.db.attendance.find_one({
                "student_id": student['student_id'],
                # FIX: Schedule_id must be compared to the ObjectId in the attendance collection
                "schedule_id": lecture['_id']
            })
            if not attendance_record:
                absences += 1
        
        # --- START OF LOGIC CHANGE ---
        # Separated into two 'if' statements instead of 'if/elif'.
        
        # Condition 1: Check for parent warning
        if absences >= PARENT_WARNING_THRESHOLD:
            send_parent_warning_email(student)
            warnings_sent += 1
        
        # Condition 2: Check for student warning
        # This will now run even if the parent warning was also sent.
        if absences >= STUDENT_WARNING_THRESHOLD:
            send_student_warning_email(student)
            # We only increment warnings_sent on the parent email to avoid double counting
            if absences < PARENT_WARNING_THRESHOLD:
                warnings_sent += 1
        # --- END OF LOGIC CHANGE ---
            
    return f"Absenteeism check complete. Sent warnings regarding {warnings_sent} student(s)."

@app.route('/trigger_absentee_check')
def trigger_absentee_check():
    """A secure route for an admin to manually trigger the absenteeism check."""
    if not session.get('logged_in'):
        flash('You must be logged in as an admin to perform this action.', 'danger')
        return redirect(url_for('login'))
        
    result_message = check_for_absenteeism()
    flash(result_message, 'info')
    return redirect(url_for('admin_dashboard'))


def generate_frames():
    """Generates frames and handles attendance with Liveness Detection (Blink)."""
    active_schedule, active_lecture, status = get_active_lecture()
    
    if status is None:
        error_frame = create_error_frame("No Active Lecture")
        while True: yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')

 
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        error_frame = create_error_frame("Cannot Open Camera")
        while True: yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
    
    EAR_THRESHOLD = 0.25  # Threshold for a closed eye
    EAR_CONSEC_FRAMES = 3 # Number of consecutive frames the eye must be closed
    
    blink_counter = 0
    blink_total = 0
    liveness_proven = False

    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None: continue

            try:
                landmarks, avg_ear = get_face_landmarks_and_ear(frame)
                
                if landmarks and avg_ear < EAR_THRESHOLD:
                    blink_counter += 1
                else:
                    if blink_counter >= EAR_CONSEC_FRAMES:
                        blink_total += 1
                        liveness_proven = True # Liveness is proven after one blink
                        print("Blink detected! Liveness proven.")
                    blink_counter = 0

                if landmarks:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    face_locations = face_recognition.face_locations(rgb_frame)
                    
                    if face_locations:
                        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                        face_encoding = face_encodings[0] # Process first face
                        
                        name = "Unknown"
                        student_id = None
                        
                        if KNOWN_ENCODINGS_CACHE:
                            matches = face_recognition.compare_faces(KNOWN_ENCODINGS_CACHE, face_encoding, tolerance=0.6)
                            if True in matches:
                                first_match_index = matches.index(True)
                                student_id = KNOWN_IDS_CACHE[first_match_index]
                                name = KNOWN_NAMES_CACHE.get(student_id, 'Error')

                                # --- UPDATED ATTENDANCE LOGIC with Liveness Check ---
                                if status == "MARKING_OPEN" and liveness_proven:
                                    existing_log = mongo.db.attendance.find_one({ "student_id": student_id, "schedule_id": active_schedule['_id'] })
                                    if not existing_log:
                                        log_entry = { "student_id": student_id, "schedule_id": active_schedule['_id'], "timestamp": datetime.now() }
                                        mongo.db.attendance.insert_one(log_entry)
                                        print(f"Attendance logged for {name} in {active_lecture['lecture_name']}")
                                        liveness_proven = False 
                        
                        
                        (top, right, bottom, left) = face_locations[0]
                        color = (0, 255, 0) if student_id and liveness_proven else (0, 255, 255) 
                        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                        
                        label = name
                        if student_id and status == "LECTURE_ONGOING_LATE":
                            label += " (Late)"
                        elif student_id and not liveness_proven:
                             label += " (Blink to confirm)"

                        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

            except Exception as e:
                print(f"Error processing frame: {e}")

            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret: continue
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        camera.release()


def generate_admin_frames():
    """Generates a simple video stream for the admin dashboard without any logic."""
    if CAMERA_INDEX == -1:
        error_frame = create_error_frame("Camera Not Found")
        while True: yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        error_frame = create_error_frame("Cannot Open Camera")
        while True: yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
    
    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                continue
            
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        camera.release()
        
@app.route('/edit_student/<student_id>', methods=['GET', 'POST'])
def edit_student(student_id):
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    # Find the student being edited
    student = mongo.db.students.find_one_or_404({"student_id": student_id})

    if request.method == 'POST':
        # This block runs when the "Save Changes" button is clicked
        new_name = request.form.get('name')
        new_email = request.form.get('email')
        new_parent_email = request.form.get('parent_email')

        # Update the student's data in the database
        mongo.db.students.update_one(
            {"student_id": student_id},
            {"$set": {
                "name": new_name,
                "email": new_email,
                "parent_email": new_parent_email
            }}
        )

        # Reload the cache to reflect the name change
        load_known_faces_from_db()

        flash(f"Successfully updated details for {new_name}.", 'success')
        return redirect(url_for('admin_dashboard'))

    # This block runs when the page is first loaded (GET request)
    # It passes the current student data to the new template
    return render_template('edit_student.html', student=student)

@app.route('/delete_student/<student_id>', methods=['POST'])
def delete_student(student_id):
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    # Find the student document to get their name for the flash message
    student_to_delete = mongo.db.students.find_one({"student_id": student_id})

    if not student_to_delete:
        flash('Error: Student not found.', 'danger')
        return redirect(url_for('admin_dashboard'))

    # 1. Delete the student from the 'students' collection
    mongo.db.students.delete_one({"student_id": student_id})

    # 2. Delete all attendance records associated with this student
    delete_result = mongo.db.attendance.delete_many({"student_id": student_id})

    # 3. Reload the in-memory cache to remove the deleted student's data
    load_known_faces_from_db()
    
    student_name = student_to_delete.get('name', 'Unknown')
    flash(f"Student '{student_name}' ({student_id}) and their {delete_result.deleted_count} attendance records have been deleted.", 'success')
    
    return redirect(url_for('admin_dashboard'))

@app.route('/admin_video_feed')
def admin_video_feed():
    return Response(generate_admin_frames(), mimetype='multipart/x-mixed-replace; boundary=frame') 
        
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture_encoding', methods=['POST'])
def capture_encoding():
    """Captures a single frame, finds a face, and returns its encoding."""
    if CAMERA_INDEX == -1:
        return jsonify({"error": "No camera found."})

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        return jsonify({"error": "Could not open camera."})

    try:
        success, frame = camera.read()
        if not success or frame is None:
            return jsonify({"error": "Failed to capture a valid frame from camera."})

        # IMPROVEMENT: Add a try-except block here as well for robustness.
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            if not face_encodings:
                return jsonify({"error": "No face detected in the frame. Please try again."})
            
            return jsonify({"encoding": face_encodings[0].tolist()})
        
        except Exception as e:
            print(f"Error during capture encoding: {e}")
            return jsonify({"error": "An internal error occurred during face processing."})

    finally:
        camera.release()

@app.route('/attendance_log')
def attendance_log():
    # Corrected unpacking: capturing all three return values
    active_schedule, active_lecture, status = get_active_lecture()

    if not active_schedule:
        return jsonify([]) # Return an empty list if no lecture is active

    # Find all attendance records for the current active schedule_id
    log_cursor = mongo.db.attendance.find({
        "schedule_id": active_schedule['_id']
    }).sort("timestamp", -1)

    # We need to look up the student's name for each log entry
    today_log = []
    for entry in log_cursor:
        student = mongo.db.students.find_one({"student_id": entry['student_id']})
        if student:
            today_log.append({
                'id': entry['student_id'],
                'name': student.get('name', 'N/A'),
                'timestamp': entry['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
            })
    
    return jsonify(today_log)

@app.route('/')
def index():
    # FIX: Correctly unpack the three return values from get_active_lecture()
    active_schedule, active_lecture, status = get_active_lecture()
    student_count = mongo.db.students.count_documents({})
    
    return render_template(
        'index.html', 
        student_count=student_count,
        active_lecture=active_lecture,
        active_schedule=active_schedule,
        status=status # Pass status to the template if needed
    )
    
    
if __name__ == '__main__':
    if not all([ADMIN_USERNAME, ADMIN_HASHED_PASSWORD, app.config["SECRET_KEY"]]):
        print("\nCRITICAL ERROR: Environment variables are not set.")
        print("Please create a .env file with ADMIN_USERNAME, ADMIN_HASHED_PASSWORD, and SECRET_KEY.\n")
    else:
        
        app.run(debug=True, threaded=True, use_reloader=False)
        
""" db.schedule.insertOne({
  "lecture_id": ObjectId("68e7de062f17c97f0016c9b7"), // Real ID for Machine Learning Lab
  "day_of_week": "Wednesday",
  "start_time": "12:25", 
  "end_time": "13:10",   
  "course_code": "TEST_ML_LAB_002", 
  "course_name": "Testing ML Lab Schedule (3:55 PM)"
});"""

"""db.schedule.deleteOne({ "course_code": "TEST_ML_LAB_002" });"""