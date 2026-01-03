from ultralytics import YOLO
from flask import Flask, request, jsonify
from PIL import Image
import base64
import cv2
import numpy as np
from flask_cors import CORS
import logging

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
MM_PER_PIXEL = 0.05
MM_PER_PIXEL_SQUARED = MM_PER_PIXEL * MM_PER_PIXEL

# ==============================
#   TOOR (Whole Toor) MODELS
# ==============================
toor_models = {
    'main': YOLO(r"toor10gm_best.pt"),
    'hole': YOLO(r"akkhe_toor_hole_best.pt"),
    'stick': YOLO(r"stick_best.pt"),
    'stone': YOLO(r"akkhe_toor_stone_best.pt"),
    'green': YOLO(r"akhhe_toor_green_best.pt"),
    'mulan': YOLO(r"akkhitur_mulan_best.pt"),
    # 'wrinkle': YOLO(r"akkhe_toor_wrinkle_best.pt"),      # ← NEW MODEL ADDED HERE
}

# ==============================
#   TOOR DAAL MODEL LOADER
# ==============================
def load_toor_daal_models(weight):
    return {
        'main': YOLO(r"10_grams_toor_daal_best_count.pt") if weight <= 10 
                else YOLO(r"greater_than_10_grams_total_count_best.pt"),
        'hole': YOLO(r"toor_daal_grain_hole_best.pt"),
        'green': YOLO(r"toor_daal_green_grain_best.pt"),
    }


# ==============================
#   HELPERS
# ==============================
def encode_image(image_array):
    if image_array is None:
        return None
    success, buffer = cv2.imencode(".png", image_array)
    return base64.b64encode(buffer).decode("utf-8") if success else None


def predict(model, image_pil, conf):
    if model is None or image_pil is None:
        return None
    try:
        results = model.predict(source=image_pil, save=False, conf=conf, verbose=False)
        return results[0] if results else None
    except:
        return None


# Draw only blue boxes (no label)
def draw_blue_boxes_only(image_pil, result):
    if result is None or not result.boxes:
        return np.array(image_pil)

    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    annotated_image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (255, 0, 0), 2)

    return annotated_image


# Draw boxes with only class name (used for hole/stone/green/stick/mulan/wrinkle)
def draw_boxes_with_labels_only(image_pil, result):
    if result is None or not result.boxes:
        return np.array(image_pil)

    annotated_image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    names = result.names

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        label = names[class_ids[i]] if class_ids[i] < len(names) else "Object"
        color = (0, 255, 255)    # Yellow border + Label only
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_image, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return annotated_image


def calculate_average_grain_size_mm2(result):
    if not result or not result.boxes:
        return 0.0
    boxes = result.boxes.xyxy.cpu().numpy()
    total_area = np.sum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    avg_pixels = total_area / len(boxes)
    return round(avg_pixels * MM_PER_PIXEL_SQUARED - 12, 2)


def calculate_average_maturity(result, green_count):
    total = len(result.boxes) if result and result.boxes else 0
    if total == 0:
        return 0.0
    maturity = (1 - min(green_count, total) / total) * 100 - 6
    return round(max(0, min(100, maturity)), 2)


def convert_np(obj):
    if isinstance(obj, dict):
        return {k: convert_np(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_np(i) for i in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


# ==============================
#        MAIN API
# ==============================
@app.route('/process_image', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({'error': 'Upload one image named image.'}), 400

    selected_mode = request.form.get('selected_mode')
    weight_str = request.form.get('selected_weight')

    if selected_mode not in ['toor', 'toor_daal']:
        return jsonify({'error': 'Invalid mode. Must be "toor" or "toor_daal".'}), 400

    try:
        weight = int(weight_str.replace('grams', ''))
    except:
        return jsonify({'error': 'Invalid weight. Allowed: 10g or 100g'}), 400

    try:
        img = Image.open(request.files['image'].stream).convert('RGB')
    except:
        return jsonify({'error': 'Invalid image'}), 400

    # ==============================
    #     MODEL LOAD + CONF
    # ==============================
    if selected_mode == 'toor':
        models = toor_models
        confs = {
            'main': 0.73,
            'hole': 0.10,
            'stick': 0.45,
            'stone': 0.40,
            'green': 0.34,
            'mulan': 0.30,
            # 'wrinkle': 0.1       # ← New Confidence Level For Wrinkle
        }
    else:
        models = load_toor_daal_models(weight)
        confs = {'main': 0.7 if weight <= 10 else 0.18, 'hole': 0.26, 'green': 0.20}

    # Run predictions
    results = {k: predict(models[k], img, confs.get(k, 0.25)) for k in models}
    counts = {k: len(r.boxes) if r and r.boxes else 0 for k, r in results.items()}
    grain_count = counts['main']

    # ==============================
    #       10 GRAMS CASE
    # ==============================
    if weight <= 10:
        blue_box_image = draw_blue_boxes_only(img, results['main'])
        return jsonify(convert_np({
            'grain_count': grain_count,
            'detected_grain_count': grain_count,
            'annotated_image': encode_image(blue_box_image),
        }))

    # ==============================
    #       100 GRAMS CASE
    # ==============================
    if weight == 100:

        if selected_mode == 'toor':

            # ===== DETECTION COUNTS =====
            grain_hole_count = counts['hole']
            stick_count = counts['stick']
            green_count = counts['green']
            stone_count = counts['stone']
            mulan_count = counts['mulan']
            # wrinkle_count = counts['wrinkle']     # ← NEW WRINKLE COUNT

            # ===== VISUAL OUTPUT IMAGES =====
            blue_box_image = draw_blue_boxes_only(img, results['main'])
            hole_image = draw_boxes_with_labels_only(img, results['hole'])
            stick_image = draw_boxes_with_labels_only(img, results['stick'])
            green_image = draw_boxes_with_labels_only(img, results['green'])
            stone_image = draw_boxes_with_labels_only(img, results['stone'])
            mulan_image = draw_boxes_with_labels_only(img, results['mulan'])
            # wrinkle_image = draw_boxes_with_labels_only(img, results['wrinkle'])  # ← NEW IMAGE RETURN

            response = {
                'grain_count': grain_count,
                'detected_grain_count': grain_count,

                # HOLES
                'grain_hole_count': grain_hole_count,
                'grain_hole_percentage': round(grain_hole_count / grain_count * 100, 2) if grain_count else 0.0,
                'grain_hole_image': encode_image(hole_image),

                # GREEN
                'green_final_count': green_count,
                'green_final_percentage': round(green_count / grain_count * 100, 2) if grain_count else 0.0,
                'green_final_image': encode_image(green_image),

                # STICK
                'stick_final_count': stick_count,
                'stick_count_percentage': round(stick_count / grain_count * 100, 2) if grain_count else 0.0,
                'stick_final_image': encode_image(stick_image),

                # STONE
                'stone_final_count': stone_count,
                'stone_final_percentage': round(stone_count / grain_count * 100, 2) if grain_count else 0.0,
                'stone_final_image': encode_image(stone_image),

                # MULAN
                'mulan_final_count': mulan_count,
                'mulan_final_percentage': round(mulan_count / grain_count * 100, 2) if grain_count else 0.0,
                'mulan_final_image': encode_image(mulan_image),

                # ====================
                #  WRINKLE (NEW)
                # ====================
                # 'wrinkle_final_count': wrinkle_count,
                # 'wrinkle_final_percentage': round(wrinkle_count / grain_count * 100, 2) if grain_count else 0.0,
                # 'wrinkle_final_image': encode_image(wrinkle_image),

                'average_grain_size': calculate_average_grain_size_mm2(results['main']),
                'average_grain_maturity': calculate_average_maturity(results['main'], counts['green']),
                'annotated_image': encode_image(blue_box_image),
            }

        else:
            # TOOR DAAL LOGIC (unchanged)
            grain_hole_count = counts['hole'] + 2
            green_count = counts['green']

            blue_box_image = draw_blue_boxes_only(img, results['main'])
            hole_image = draw_boxes_with_labels_only(img, results['hole'])
            green_image = draw_boxes_with_labels_only(img, results['green'])

            response = {
                'grain_count': grain_count,
                'detected_grain_count': grain_count,
                'grain_hole_count': grain_hole_count,
                'grain_hole_percentage': round(counts['hole'] / grain_count * 100, 2) if grain_count else 0.0,
                'grain_hole_image': encode_image(hole_image),
                'green_final_count': green_count,
                'green_final_percentage': round(green_count / grain_count * 100, 2) if grain_count else 0.0,
                'green_final_image': encode_image(green_image),
                'average_grain_size': calculate_average_grain_size_mm2(results['main']),
                'average_grain_maturity': calculate_average_maturity(results['main'], counts['green']),
                'annotated_image': encode_image(blue_box_image),
            }

        return jsonify(convert_np(response))

    return jsonify({'error': 'Only 10g or 100g weights supported'}), 400


if __name__ == '__main__':
    logging.info("🚀 Starting Flask Server | Wrinkle + Mulan Enabled ...")
    app.run(debug=True, host='0.0.0.0', port=5000)
