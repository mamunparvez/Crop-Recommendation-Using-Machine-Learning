import os
import requests
from flask import Flask, request, render_template, jsonify
import numpy as np
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- ideal data (unchanged) ---
ideal_all_features_dict = {
    'Barley': {'N': 71.92592592592592, 'P': 59.60493827160494, 'K': 104.94444444444444, 'temperature': 27.5, 'humidity': 53.93086419753086, 'ph': 6.817962962962963, 'rainfall': 174.98679012345679},
    'Cotton': {'N': 68.78260869565217, 'P': 53.44202898550725, 'K': 106.68840579710145, 'temperature': 27.246159420289853, 'humidity': 53.468405797101454, 'ph': 6.708405797101449, 'rainfall': 171.8177536231884},
    'Maize': {'N': 68.04838709677419, 'P': 63.774193548387096, 'K': 96.69354838709677, 'temperature': 27.102096774193548, 'humidity': 53.079193548387096, 'ph': 6.8483064516129035, 'rainfall': 178.8264516129032},
    'Rice': {'N': 70.42207792207792, 'P': 61.214285714285715, 'K': 97.20779220779221, 'temperature': 27.343636363636364, 'humidity': 53.52987012987013, 'ph': 6.55487012987013, 'rainfall': 172.12662337662337},
    'Soybean': {'N': 72.33116883116882, 'P': 59.85064935064935, 'K': 97.82467532467533, 'temperature': 27.55116883116883, 'humidity': 55.71590909090909, 'ph': 6.773636363636364, 'rainfall': 175.15155844155845},
    'Sugarcane': {'N': 67.26865671641791, 'P': 57.35820895522388, 'K': 105.44029850746269, 'temperature': 27.56462686567164, 'humidity': 56.45619402985075, 'ph': 6.724029850746269, 'rainfall': 176.7055223880597},
    'Wheat': {'N': 72.5, 'P': 59.80597014925373, 'K': 101.23880597014926, 'temperature': 28.608358208955224, 'humidity': 55.68425373134328, 'ph': 6.568059701492538, 'rainfall': 174.31305970149253}
}

ideal_npk = {
    'Barley': {'N': 71.92592592592592, 'P': 59.60493827160494, 'K': 104.94444444444444},
    'Cotton': {'N': 68.78260869565217, 'P': 53.44202898550725, 'K': 106.68840579710145},
    'Maize': {'N': 68.04838709677419, 'P': 63.774193548387096, 'K': 96.69354838709677},
    'Rice': {'N': 70.42207792207792, 'P': 61.214285714285715, 'K': 97.20779220779221},
    'Soybean': {'N': 72.33116883116882, 'P': 59.85064935064935, 'K': 97.82467532467533},
    'Sugarcane': {'N': 67.26865671641791, 'P': 57.35820895522388, 'K': 105.44029850746269},
    'Wheat': {'N': 72.5, 'P': 59.80597014925373, 'K': 101.23880597014926}
}

# OpenWeather key (kept if present in your file)
OPENWEATHER_API_KEY = "b3f22ba74dd0d42a60576f0f03573d24"

app = Flask(__name__)

# load model/scalers if present
model = None
sc = None
mx = None
startup_error = None

def load_pickle_safe(fname):
    p = os.path.join(os.path.dirname(__file__), fname)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p, 'rb') as f:
        return pickle.load(f)

try:
    model = load_pickle_safe('model.pkl')
    sc = load_pickle_safe('standscaler.pkl')
    mx = load_pickle_safe('minmaxscaler.pkl')
    logger.info("Model and scalers loaded successfully.")
except FileNotFoundError as e:
    logger.error("Model file not found: %s", e)
    startup_error = f"Error: Could not find file {os.path.basename(str(e))}. Please ensure model.pkl, standscaler.pkl, and minmaxscaler.pkl are present."
except Exception as e:
    logger.exception("Failed to load model files")
    startup_error = "Error: Could not load model files (they may be incompatible or corrupt). Check terminal for details."

@app.route('/')
def index():
    if startup_error:
        return render_template("index.html", result_error=startup_error)
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def predict():
    try:
        if startup_error:
            return render_template("index.html", result_error=startup_error)

        fields = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
        data = {}
        for f in fields:
            if f not in request.form:
                return render_template('index.html', result_error=f"Error: Missing form field - {f}. Please fill out all 7 fields.")
            try:
                data[f] = float(request.form[f])
            except ValueError:
                return render_template('index.html', result_error="Error: Please enter valid numbers in all fields.")

        feature_list = [data['Nitrogen'], data['Phosphorus'], data['Potassium'],
                        data['Temperature'], data['Humidity'], data['pH'], data['Rainfall']]
        single_pred = np.array(feature_list).reshape(1, -1)

        try:
            mx_features = mx.transform(single_pred)
            sc_mx_features = sc.transform(mx_features)
            prediction_num = model.predict(sc_mx_features)[0]
        except Exception as e:
            logger.exception("Error during preprocessing/prediction")
            return render_template('index.html', result_error="An error occurred while processing the model prediction. Check server logs.")

        crop_dict = {
            0: 'Barley', 1: 'Cotton', 2: 'Maize', 3: 'Rice',
            4: 'Soybean', 5: 'Sugarcane', 6: 'Wheat'
        }

        if prediction_num not in crop_dict:
            return render_template('index.html', result_error=f"Error: Model predicted an unknown value: {prediction_num}")

        crop_name = crop_dict[prediction_num]

        if crop_name not in ideal_npk or crop_name not in ideal_all_features_dict:
            return render_template('index.html', result_error=f"Error: No ideal data found for predicted crop: {crop_name}")

        ideal_n = ideal_npk[crop_name]['N']
        ideal_p = ideal_npk[crop_name]['P']
        ideal_k = ideal_npk[crop_name]['K']

        N = data['Nitrogen']; P = data['Phosphorus']; K = data['Potassium']

        n_diff = max(0, ideal_n - N)
        p_diff = max(0, ideal_p - P)
        k_diff = max(0, ideal_k - K)

        n_rec = f"{n_diff:.2f} kg/ha" if n_diff > 0 else "✓ (Sufficient)"
        p_rec = f"{p_diff:.2f} kg/ha" if p_diff > 0 else "✓ (Sufficient)"
        k_rec = f"{k_diff:.2f} kg/ha" if k_diff > 0 else "✓ (Sufficient)"

        user_data = [N, P, K, data['Temperature'], data['Humidity'], data['pH'], data['Rainfall']]
        ideal_data_all = ideal_all_features_dict[crop_name]
        ideal_data = [
            ideal_data_all['N'], ideal_data_all['P'], ideal_data_all['K'],
            ideal_data_all['temperature'], ideal_data_all['humidity'],
            ideal_data_all['ph'], ideal_data_all['rainfall']
        ]

        # -------------------------
        # Build "why" explanation
        # -------------------------
        feature_names = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
        diffs = []
        for i, fname in enumerate(feature_names):
            u = float(user_data[i])
            ideal = float(ideal_data[i]) if ideal_data[i] is not None else 0.0
            # avoid divide by zero; compute relative difference
            rel = abs(u - ideal) / (abs(ideal) + 1e-6)
            diffs.append((fname, u, ideal, rel))

        # sort by relative difference ascending => closest features first
        diffs_sorted = sorted(diffs, key=lambda x: x[3])
        best_three = diffs_sorted[:3]
        worst_two = sorted(diffs, key=lambda x: x[3], reverse=True)[:2]

        why_list = []
        why_list.append(f"The model predicts {crop_name} because your inputs are most similar to historical ideal conditions for {crop_name}.")
        why_list.append("Top matching conditions:")

        for fname, u, ideal, rel in best_three:
            percent = rel * 100
            why_list.append(f"• {fname}: you entered {u:.2f}, ideal {ideal:.2f} — close ({percent:.1f}% relative difference).")

        if worst_two:
            why_list.append("Main deviations to watch:")
            for fname, u, ideal, rel in worst_two:
                percent = rel * 100
                # give friendly advice for N/P/K and rainfall
                advice = ""
                if fname in ('Nitrogen', 'Phosphorus', 'Potassium'):
                    if u < ideal:
                        advice = "Consider supplementing fertilizer for this nutrient."
                    else:
                        advice = "Level is above usual ideal — ensure it does not cause imbalance."
                elif fname == 'Rainfall':
                    if u < ideal:
                        advice = "Rainfall is lower than ideal — irrigation or drought-tolerant variety may be needed."
                    else:
                        advice = "Rainfall higher than ideal — ensure proper drainage."
                elif fname == 'Temperature':
                    advice = "Temperature differs from ideal; check local planting window."
                elif fname == 'Humidity':
                    advice = "Humidity differs; monitor for pests/diseases if very high."
                elif fname == 'pH':
                    advice = "Soil pH deviates; consider lime or sulfur to adjust pH if needed."

                why_list.append(f"• {fname}: you entered {u:.2f}, ideal {ideal:.2f} — {percent:.1f}% difference. {advice}")

        # -------------------------
        # Render template with why_list
        # -------------------------
        return render_template('index.html',
                               result=crop_name,
                               n_rec=n_rec, p_rec=p_rec, k_rec=k_rec,
                               user_data=user_data, ideal_data=ideal_data,
                               why_list=why_list)

    except Exception as e:
        logger.exception("Unexpected error in /predict")
        return render_template('index.html', result_error=f"An unexpected error occurred: {str(e)}")

@app.route('/get_weather', methods=['POST'])
def get_weather():
    data = request.get_json()
    if not data or 'lat' not in data or 'lon' not in data:
        return jsonify({'error': 'Invalid location data.'}), 400

    lat = data['lat']
    lon = data['lon']

    if not OPENWEATHER_API_KEY:
        return jsonify({'error': 'No API key configured for OpenWeather. Please set OPENWEATHER_API_KEY on the server.'}), 400

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {'lat': lat, 'lon': lon, 'units': 'metric', 'appid': OPENWEATHER_API_KEY}

    try:
        resp = requests.get(url, params=params, timeout=8)
    except requests.exceptions.RequestException:
        logger.exception("Weather API connection error")
        return jsonify({'error': 'Weather service connection error.'}), 500

    if resp is None:
        return jsonify({'error': 'No response from weather service.'}), 500

    try:
        weather_data = resp.json()
    except ValueError:
        return jsonify({'error': 'Invalid JSON from weather service.'}), 500

    if resp.status_code != 200:
        message = weather_data.get('message', 'Unknown error from weather service.')
        return jsonify({'error': message}), resp.status_code

    main = weather_data.get('main', {})
    temperature = main.get('temp')
    humidity = main.get('humidity')

    if temperature is None or humidity is None:
        return jsonify({'error': 'Weather data incomplete.'}), 500

    return jsonify({'temperature': temperature, 'humidity': humidity})

if __name__ == "__main__":
    app.run(host='127.0.0.1', port=5000, debug=True)
