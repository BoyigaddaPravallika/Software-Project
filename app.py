# app.py
import os
import logging
from flask import (
    Flask, request, jsonify, send_from_directory,
    render_template, abort, url_for
)
from werkzeug.utils import secure_filename
import numpy as np
import json
import uuid
import tensorflow as tf
import joblib 
import requests  # ADD THIS
 # for scaler + label encoder

# ---------- Configuration ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Weather API (OpenWeatherMap)
WEATHER_API_KEY = "2b906288c956481f80a135706252311"
  # set this in your env

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Optional override from environment
MODEL_PATH_ENV = os.environ.get('MODEL_PATH', '').strip()

# Plant disease CNN model
MODEL_FILE_H5 = os.path.join(BASE_DIR, 'models', 'plant_disease_9layer_cnn.h5')

# Crop recommendation MLP + utilities
CROP_MODEL_FILE = os.path.join(BASE_DIR, 'models', 'crop_recommendation_mlp.h5')
CROP_SCALER_FILE = os.path.join(BASE_DIR, 'models', 'scaler.pkl')
CROP_LABEL_ENCODER_FILE = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploadimages')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
DEFAULT_MAX_UPLOAD = 6 * 1024 * 1024  # 6 MB

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('MAX_CONTENT_LENGTH', DEFAULT_MAX_UPLOAD))

size_env = os.environ.get('MODEL_INPUT_SIZE', '128,128')
try:
    TARGET_HEIGHT, TARGET_WIDTH = map(int, size_env.split(','))
except Exception:
    TARGET_HEIGHT, TARGET_WIDTH = 160, 160

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('agri_pro')

# ---------- Model label list (must match training order) ----------
MODEL_LABELS = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry___healthy",
    "Cherry___Powdery_mildew",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Corn___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Strawberry___Leaf_scorch",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]

# ---------- Load disease meta (cause/cure) from JSON ----------
plant_json_path = os.path.join(BASE_DIR, 'plant_disease.json')
disease_meta = {}  # name -> {"cause":..., "cure":...}

if os.path.isfile(plant_json_path):
    try:
        with open(plant_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list) and data and isinstance(data[0], dict):
            for item in data:
                name = item.get("name")
                if not name:
                    continue
                disease_meta[name] = {
                    "cause": item.get("cause", ""),
                    "cure":  item.get("cure", ""),
                }
            logger.info("Loaded plant_disease.json with %d disease entries", len(disease_meta))
        else:
            logger.warning("plant_disease.json format unexpected, not using meta mapping")

    except Exception as e:
        logger.exception("Failed to load plant_disease.json: %s", e)
else:
    logger.info("No plant_disease.json found — disease_meta will be empty.")

# ---------- Load models ----------
model = None              # plant disease model
crop_model = None         # crop recommendation MLP
crop_scaler = None        # StandardScaler or similar
crop_label_encoder = None # LabelEncoder

def try_load_model(path, desc=None):
    """Try loading a Keras/SavedModel from 'path'."""
    global model
    try:
        model = tf.keras.models.load_model(path)
        logger.info("Loaded model (%s) from: %s", desc or "model", path)
        return True
    except Exception as e:
        logger.exception("Error loading %s from %s: %s", desc or "model", path, e)
        model = None
        return False

def load_crop_recommendation_assets():
    """Load crop recommendation MLP, scaler and label encoder."""
    global crop_model, crop_scaler, crop_label_encoder

    # model
    if os.path.isfile(CROP_MODEL_FILE):
        try:
            crop_model = tf.keras.models.load_model(CROP_MODEL_FILE)
            logger.info("Loaded crop recommendation model from %s", CROP_MODEL_FILE)
        except Exception as e:
            logger.exception("Failed to load crop recommendation model: %s", e)
            crop_model = None
    else:
        logger.warning("Crop recommendation model file not found: %s", CROP_MODEL_FILE)

    # scaler
    if os.path.isfile(CROP_SCALER_FILE):
        try:
            crop_scaler = joblib.load(CROP_SCALER_FILE)
            logger.info("Loaded crop scaler from %s", CROP_SCALER_FILE)
        except Exception as e:
            logger.exception("Failed to load crop scaler: %s", e)
            crop_scaler = None
    else:
        logger.warning("Crop scaler file not found: %s", CROP_SCALER_FILE)

    # label encoder
    if os.path.isfile(CROP_LABEL_ENCODER_FILE):
        try:
            crop_label_encoder = joblib.load(CROP_LABEL_ENCODER_FILE)
            logger.info("Loaded crop label encoder from %s", CROP_LABEL_ENCODER_FILE)
        except Exception as e:
            logger.exception("Failed to load crop label encoder: %s", e)
            crop_label_encoder = None
    else:
        logger.warning("Crop label encoder file not found: %s", CROP_LABEL_ENCODER_FILE)

# 1) If MODEL_PATH env var set, try that first for disease model
if MODEL_PATH_ENV:
    try_load_model(MODEL_PATH_ENV, desc="MODEL_PATH env")

# 2) Try your new 9-layer CNN .h5 model for disease
if model is None and os.path.isfile(MODEL_FILE_H5):
    try_load_model(MODEL_FILE_H5, desc="plant_disease_9layer_cnn.h5")

if model is None:
    logger.warning(
        "No TF model loaded for disease detection.\n"
        "Checked:\n"
        "  ENV MODEL_PATH = %r\n"
        "  H5 file        = %s",
        MODEL_PATH_ENV or None,
        MODEL_FILE_H5,
    )
else:
    # sanity check: last layer size vs labels
    try:
        out_shape = model.output_shape[-1]
        if out_shape != len(MODEL_LABELS):
            logger.warning(
                "Model output size (%d) != len(MODEL_LABELS) (%d). Check label list!",
                out_shape, len(MODEL_LABELS)
            )
    except Exception:
        pass

# Load crop recommendation assets
load_crop_recommendation_assets()

# ---------- Helpers ----------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_features(image_path, target_size=(TARGET_HEIGHT, TARGET_WIDTH)):
    img = tf.keras.utils.load_img(image_path, target_size=target_size)
    arr = tf.keras.utils.img_to_array(img)
    arr = arr.astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def template_exists(name):
    return os.path.exists(os.path.join(BASE_DIR, 'templates', name))

# ---------- Routes ----------

# Root -> homepage
@app.route('/')
def home_page():
    return render_template('home.html')

# crop-diagnosis route
@app.route('/crop-diagnosis')
def crop_diagnosis_page():
    return render_template('crop-diagnosis.html')

# soil report route (crop recommendation UI)
@app.route('/soil')
def soil_page():
    if template_exists('soil.html'):
        return render_template('soil.html')
    abort(404)

# weather route
@app.route('/weather')
def weather_page():
    if template_exists('weather.html'):
        return render_template('weather.html')
    abort(404)

# login and create-account routes
@app.route('/login')
def login_page():
    if template_exists('login.html'):
        return render_template('login.html')
    abort(404)

@app.route('/create-account')
def create_account_page():
    if template_exists('createaccount.html'):
        return render_template('createaccount.html')
    abort(404)

# Generic helper route: render any template file if it exists
@app.route('/page/<path:page>')
def render_template_if_exists(page):
    page = os.path.basename(page)  # sanitize
    if template_exists(page):
        return render_template(page)
    abort(404)

# Serve uploaded images
@app.route('/uploadimages/<path:filename>')
def uploaded_images(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ---------- Crop recommendation JSON API ----------
@app.route('/predict', methods=['POST'])
def predict_crop():
    """
    Accepts JSON with keys:
    Nitrogen, Phosporus, Potassium, Temperature, Humidity, Ph, Rainfall
    and returns a recommended crop + image URL.
    """
    if crop_model is None:
        return jsonify({
            "success": False,
            "error": "Crop recommendation model not loaded on server."
        }), 500

    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({
            "success": False,
            "error": "Invalid or missing JSON body."
        }), 400

    required_keys = ["Nitrogen", "Phosporus", "Potassium",
                     "Temperature", "Humidity", "Ph", "Rainfall"]
    missing = [k for k in required_keys if k not in data]
    if missing:
        return jsonify({
            "success": False,
            "error": "Missing keys: " + ", ".join(missing)
        }), 400

    try:
        features = np.array([[
            float(data["Nitrogen"]),
            float(data["Phosporus"]),
            float(data["Potassium"]),
            float(data["Temperature"]),
            float(data["Humidity"]),
            float(data["Ph"]),
            float(data["Rainfall"]),
        ]], dtype=np.float32)
    except Exception:
        return jsonify({
            "success": False,
            "error": "Could not convert inputs to numeric values."
        }), 400

    X = features
    if crop_scaler is not None:
        try:
            X = crop_scaler.transform(X)
        except Exception as e:
            logger.exception("Scaler transform failed: %s", e)

    try:
        preds = crop_model.predict(X)
        # assume softmax probabilities
        if preds.ndim == 2 and preds.shape[0] == 1:
            class_idx = int(np.argmax(preds[0]))
        else:
            class_idx = int(np.argmax(preds))

        if crop_label_encoder is not None:
            crop_name = crop_label_encoder.inverse_transform([class_idx])[0]  # e.g. "rice"
        else:
            crop_name = str(class_idx)

        # build image URL: e.g. static/crops/rice.jpg
        image_filename = f"crops/{crop_name}.jpg"
        image_url = url_for('static', filename=image_filename)

    except Exception as e:
        logger.exception("Crop prediction error: %s", e)
        return jsonify({
            "success": False,
            "error": "Crop prediction failed."
        }), 500

    return jsonify({
        "success": True,
        "result": crop_name,
        "image_url": image_url
    })


# ---------- Form-based diagnosis result page ----------
@app.route('/diagnosis/result', methods=['POST'])
def diagnosis_result():
    """Handle form upload from crop-diagnosis.html and show result page."""
    if 'image' not in request.files:
        return "No image file in request", 400

    file = request.files['image']
    if file.filename == '':
        return "No file selected", 400

    if not allowed_file(file.filename):
        return "File type not allowed", 400

    filename = secure_filename(file.filename)
    if len(filename) > 200:
        filename = filename[-180:]
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)

    try:
        file.save(save_path)
    except Exception as e:
        logger.exception("Failed to save upload: %s", e)
        return "Failed to save file", 500

    if model is None:
        logger.error("Model not loaded but diagnosis requested.")
        return "Model not loaded on server. Check logs.", 500

    try:
        x = extract_features(save_path, target_size=(TARGET_HEIGHT, TARGET_WIDTH))
        preds = model.predict(x)
        probs = preds[0].tolist()

        idx = int(np.argmax(probs))
        label = MODEL_LABELS[idx] if idx < len(MODEL_LABELS) else "Unknown"

        logger.info("Prediction idx=%d, label=%s, raw_probs=%s", idx, label, probs)

        meta = disease_meta.get(label, {})
        cause = meta.get("cause", "Details not available for this disease.")
        cure  = meta.get("cure", "Treatment information not available.")

        image_url = url_for('uploaded_images', filename=unique_name)

        return render_template(
            'diagnosis_result.html',
            image_url=image_url,
            disease_name=label,
            cause=cause,
            cure=cure,
        )

    except Exception as e:
        logger.exception("Prediction error for file %s: %s", save_path, e)
        return "Prediction error: %s" % str(e), 500

# ---------- Old JSON API (optional, still available) ----------
@app.route('/api/diagnosis/upload', methods=['POST'])
def api_upload():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part in request'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed. Allowed: %s' %
                                ','.join(sorted(ALLOWED_EXTENSIONS))}), 400

    filename = secure_filename(file.filename)
    if len(filename) > 200:
        filename = filename[-180:]
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)

    try:
        file.save(save_path)
    except Exception as e:
        logger.exception("Failed to save upload: %s", e)
        return jsonify({'error': 'Failed to save file'}), 500

    if model is None:
        logger.error("Model not loaded but upload received.")
        return jsonify({'error': 'Model not loaded on server. Check server logs.'}), 500

    try:
        x = extract_features(save_path, target_size=(TARGET_HEIGHT, TARGET_WIDTH))
        preds = model.predict(x)
        probs = preds[0].tolist()
        idx = int(np.argmax(probs))
        label = MODEL_LABELS[idx] if idx < len(MODEL_LABELS) else "Unknown"

        logger.info("API Prediction idx=%d, label=%s, raw_probs=%s", idx, label, probs)

        top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]
        top3 = [
            {
                'label': MODEL_LABELS[i] if i < len(MODEL_LABELS) else str(i),
                'score': float(sc)
            }
            for i, sc in top3
        ]

        return jsonify({
            'filename': unique_name,
            'label': label,
            'top3': top3
        })
    except Exception as e:
        logger.exception("Prediction error for file %s: %s", save_path, e)
        return jsonify({'error': 'Prediction error', 'details': str(e)}), 500
# ---------- Weather JSON API ----------
@app.route('/api/weather')
def api_weather():
    """
    GET /api/weather?q=CityName
    or
    GET /api/weather?lat=..&lon=..
    Uses WeatherAPI.com to return current weather + 3-day forecast.
    """
    city = (request.args.get('q') or '').strip()
    lat = (request.args.get('lat') or '').strip()
    lon = (request.args.get('lon') or '').strip()

    # Decide query: coordinates > city > default
    if lat and lon:
        q = f"{lat},{lon}"
    elif city:
        q = city
    else:
        q = "Kolkata"

    if not WEATHER_API_KEY:
        return jsonify({
            "success": False,
            "error": "Weather API key not configured."
        }), 500

    try:
        url = "http://api.weatherapi.com/v1/forecast.json"
        params = {
            "key": WEATHER_API_KEY,
            "q": q,
            "days": 4,          # today + next 3 days
            "aqi": "no",
            "alerts": "no"
        }

        resp = requests.get(url, params=params, timeout=5)
        data = resp.json()

        # WeatherAPI error handling
        if "error" in data:
            return jsonify({
                "success": False,
                "error": data["error"].get("message", "Weather API error")
            }), 400

        current = data.get("current", {})
        location = data.get("location", {})
        forecast_days = data.get("forecast", {}).get("forecastday", []) or []

        # Build compact forecast array
        forecast_out = []
        for day in forecast_days:
            day_info = day.get("day", {})
            cond = day_info.get("condition", {}) or {}
            forecast_out.append({
                "date": day.get("date"),
                "max_c": day_info.get("maxtemp_c"),
                "min_c": day_info.get("mintemp_c"),
                "condition": cond.get("text"),
                "icon": cond.get("icon")
            })

        cond_now = current.get("condition", {}) or {}

        return jsonify({
            "success": True,
            "city": location.get("name"),
            "country": location.get("country"),
            "temp_c": current.get("temp_c"),
            "humidity": current.get("humidity"),
            "wind_kmh": current.get("wind_kph"),
            "condition": cond_now.get("text"),
            "icon": cond_now.get("icon"),
            "forecast": forecast_out
        })

    except Exception as e:
        logger.exception("Weather API error: %s", e)
        return jsonify({
            "success": False,
            "error": "Failed to connect to WeatherAPI."
        }), 500

# ---------- Error handlers ----------
@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'error': 'Uploaded file too large (MAX_CONTENT_LENGTH=%d bytes)' %
                 app.config['MAX_CONTENT_LENGTH']
    }), 413

@app.errorhandler(404)
def not_found(e):
    if template_exists('404.html'):
        return render_template('404.html'), 404
    return "Not found", 404

# ---------- Run ----------
if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_ENV', '').lower() != 'production'
    port = int(os.environ.get('PORT', 5000))
    logger.info("Starting Flask app (debug=%s) on port %d", debug_mode, port)
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
