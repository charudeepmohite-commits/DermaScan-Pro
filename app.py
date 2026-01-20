import os
from flask import Flask, request, render_template, jsonify, redirect, url_for, session
import torch
import timm
from PIL import Image
from torchvision import transforms
import google.generativeai as genai
from datetime import datetime
import logging
from werkzeug.utils import secure_filename
import threading

# Set up logging
logging.basicConfig(level=logging.INFO)

# Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "12d0b049b81dddd69e7dbaa1605f6d394efdec89cefbdeb728639dd951bb698e")

# Configure upload settings
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Configure Gemini AI
try:
    api_key = os.environ.get("GEMINI_API_KEY", "AIzaSyAT9PnnmtvB3_7DzY0zNEs5quHxzJ-3F5c")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
    
    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel('models/gemini-2.0-flash-exp')
    GEMINI_AVAILABLE = True
    logging.info("Gemini AI configured successfully")
except Exception as e:
    logging.warning(f"Gemini AI not available: {e}")
    GEMINI_AVAILABLE = False

# Disease Detection Model Config
IMG_SIZE = 384
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
disease_model = None

# Load model if available
try:
    if os.path.exists("best.pt"):
        checkpoint = torch.load("best.pt", map_location="cpu", weights_only=False)
        disease_model = timm.create_model("vit_base_patch16_384", pretrained=False, num_classes=35)
        state_dict = checkpoint.get("model", checkpoint)
        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        disease_model.load_state_dict(new_state_dict)
        disease_model.eval()
        disease_model.to(device)
        
        # Optimize model for inference
        if device.type == 'cuda':
            disease_model = disease_model.half()  # Use half precision on GPU
        
        # Warm up the model
        dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)
        if device.type == 'cuda':
            dummy_input = dummy_input.half()
        with torch.no_grad():
            _ = disease_model(dummy_input)
        
        logging.info(f"Disease detection model loaded on {device}")
    else:
        logging.warning("Model not found")
except Exception as e:
    logging.error(f"Error loading model: {e}")

# Transform
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# Disease classes
CLASS_NAMES = [
    'Acne And Rosacea',
    'Actinic Keratosis Basal Cell Carcinoma And Other Malignant Lesions',
    'Atopic Dermatitis',
    'Bacterial Cellulitis',
    'Bacterial Impetigo',
    'Benign',
    'Bullous Disease',
    'Cellulitis Impetigo And Other Bacterial Infections',
    'Eczema',
    'Exanthems And Drug Eruptions',
    'Fungal Athlete Foot',
    'Fungal Nail Fungus',
    'Fungal Ringworm',
    'Hair Loss Photos Alopecia And Other Hair Diseases',
    'Healthy',
    'Herpes Hpv And Other Stds',
    'Light Diseases And Disorders Of Pigmentation',
    'Lupus And Other Connective Tissue Diseases',
    'Malignant',
    'Melanoma Skin Cancer Nevi And Moles',
    'Nail Fungus And Other Nail Disease',
    'Parasitic Cutaneous Larva Migrans',
    'Poison Ivy Photos And Other Contact Dermatitis',
    'Psoriasis Pictures Lichen Planus And Related Diseases',
    'Rashes',
    'Scabies Lyme Disease And Other Infestations And Bites',
    'Seborrheic Keratoses And Other Benign Tumors',
    'Systemic Disease',
    'Tinea Ringworm Candidiasis And Other Fungal Infections',
    'Urticaria Hives',
    'Vascular Tumors',
    'Vasculitis',
    'Viral Chickenpox',
    'Viral Shingles',
    'Warts Molluscum And Other Viral Infections'
]

# Skin Type Questions
SKIN_TYPE_QUESTIONS = [
    {
        "id": 1,
        "question": "How does your skin typically react after sun exposure without protection?",
        "options": [
            {"text": "Burns easily, never tans", "value": "dry"},
            {"text": "Burns easily, tans minimally", "value": "dry"},
            {"text": "Burns moderately, tans gradually", "value": "normal"},
            {"text": "Burns minimally, tans well", "value": "normal"},
            {"text": "Rarely burns, tans deeply", "value": "oily"},
            {"text": "Never burns, very dark skin", "value": "normal"}
        ]
    },
    {
        "id": 2,
        "question": "How often do you experience oily shine on your T-zone?",
        "options": [
            {"text": "Never", "value": "dry"},
            {"text": "Rarely", "value": "normal"},
            {"text": "Sometimes", "value": "combination"},
            {"text": "Often", "value": "oily"},
            {"text": "Always", "value": "oily"}
        ]
    },
    {
        "id": 3,
        "question": "How does your skin feel after cleansing?",
        "options": [
            {"text": "Very tight and uncomfortable", "value": "dry"},
            {"text": "Slightly tight", "value": "normal"},
            {"text": "Comfortable", "value": "normal"},
            {"text": "Still feels oily", "value": "oily"}
        ]
    },
    {
        "id": 4,
        "question": "How large are your pores?",
        "options": [
            {"text": "Almost invisible", "value": "dry"},
            {"text": "Small", "value": "normal"},
            {"text": "Medium-sized", "value": "combination"},
            {"text": "Large and noticeable", "value": "oily"}
        ]
    },
    {
        "id": 5,
        "question": "How often do you experience breakouts?",
        "options": [
            {"text": "Never", "value": "dry"},
            {"text": "Rarely", "value": "normal"},
            {"text": "Occasionally", "value": "combination"},
            {"text": "Frequently", "value": "oily"},
            {"text": "Constantly", "value": "acne_prone"}
        ]
    },
    {
        "id": 6,
        "question": "How does your skin react to new skincare products?",
        "options": [
            {"text": "Rarely reacts, tolerates most products well", "value": "normal"},
            {"text": "Sometimes gets irritated or red", "value": "sensitive"},
            {"text": "Often breaks out from new products", "value": "acne_prone"},
            {"text": "Gets very dry and flaky", "value": "dry"},
            {"text": "Becomes more oily", "value": "oily"}
        ]
    },
    {
        "id": 7,
        "question": "How does your skin look and feel in the morning?",
        "options": [
            {"text": "Tight and needs immediate moisturizer", "value": "dry"},
            {"text": "Comfortable and balanced", "value": "normal"},
            {"text": "Oily forehead and nose, normal cheeks", "value": "combination"},
            {"text": "Shiny all over", "value": "oily"},
            {"text": "Red or irritated", "value": "sensitive"}
        ]
    },
    {
        "id": 8,
        "question": "How does your skin respond to weather changes?",
        "options": [
            {"text": "Gets very dry in winter, comfortable in summer", "value": "dry"},
            {"text": "Stays relatively consistent year-round", "value": "normal"},
            {"text": "More oily in humid weather, drier in winter", "value": "combination"},
            {"text": "Always oily regardless of weather", "value": "oily"},
            {"text": "Becomes red and reactive with temperature changes", "value": "sensitive"}
        ]
    },
    {
        "id": 9,
        "question": "How often do you need to moisturize your face?",
        "options": [
            {"text": "Multiple times a day, always feels dry", "value": "dry"},
            {"text": "Once or twice daily, feels balanced", "value": "normal"},
            {"text": "Different amounts for different areas", "value": "combination"},
            {"text": "Rarely, skin feels oily with moisturizer", "value": "oily"},
            {"text": "Carefully with gentle products only", "value": "sensitive"}
        ]
    },
    {
        "id": 10,
        "question": "What best describes your skin's texture?",
        "options": [
            {"text": "Rough, flaky, or tight feeling", "value": "dry"},
            {"text": "Smooth and even", "value": "normal"},
            {"text": "Smooth in some areas, rough in others", "value": "combination"},
            {"text": "Smooth but thick, with visible pores", "value": "oily"},
            {"text": "Thin and delicate, easily irritated", "value": "sensitive"}
        ]
    }
]

def clean_disease_name(disease_name):
    """Clean and format disease name"""
    return disease_name.replace(' Photos', '').replace('Photos', '')

def analyze_skin_type(responses):
    scores = {'dry': 0, 'normal': 0, 'oily': 0, 'combination': 0, 'sensitive': 0, 'acne_prone': 0}
    
    for response in responses.values():
        if response in scores:
            scores[response] += 1
    
    primary_type = max(scores, key=scores.get)
    
    skin_types = {
        'dry': {
            'name': 'Dry Skin',
            'description': 'Your skin tends to be tight, flaky, and lacks natural oils.',
            'characteristics': [
                'Feels tight or rough after cleansing',
                'Visible flakes or dry patches',
                'Small, barely visible pores',
                'Dull or ashy complexion',
                'More prone to fine lines',
                'Easily irritated by harsh products',
                'May feel itchy or uncomfortable'
            ],
            'ingredients': [
                'Hyaluronic Acid', 'Ceramides', 'Glycerin', 'Shea Butter',
                'Squalane', 'Aloe Vera', 'Lactic Acid', 'Avocado oil'
            ],
            'avoid': [
                'Alcohol-based toners', 'Harsh sulfates', 'Over-exfoliation',
                'Hot water', 'Clay masks (frequent use)', 'Fragrance-heavy products'
            ]
        },
        'normal': {
            'name': 'Normal Skin',
            'description': 'Your skin is well-balanced with good hydration.',
            'characteristics': [
                'Balanced oil production', 'Small to medium pores',
                'Even complexion and texture', 'Rarely experiences breakouts',
                'Healthy skin barrier', 'Not overly sensitive'
            ],
            'ingredients': [
                'Niacinamide', 'Vitamin C', 'Light moisturizers',
                'Peptides', 'Green Tea Extract', 'SPF', 'Hyaluronic Acid'
            ],
            'avoid': [
                'Over-treatment with strong actives', 'Too many products',
                'Skipping sunscreen', 'Heavy, greasy creams'
            ]
        },
        'oily': {
            'name': 'Oily Skin',
            'description': 'Your skin produces excess sebum leading to shine.',
            'characteristics': [
                'Shiny appearance throughout the day', 'Large, visible pores',
                'Prone to blackheads and whiteheads', 'Frequent breakouts',
                'Makeup tends to slide off', 'Thicker skin texture'
            ],
            'ingredients': [
                'Salicylic Acid', 'Niacinamide', 'Clay masks',
                'Oil-free moisturizers', 'Retinoids', 'Witch Hazel',
                'Zinc PCA', 'Tea Tree Oil'
            ],
            'avoid': [
                'Over-cleansing', 'Skipping moisturizer', 'Heavy oils',
                'Comedogenic products', 'Thick makeup'
            ]
        },
        'combination': {
            'name': 'Combination Skin',
            'description': 'Your skin has both oily and dry areas.',
            'characteristics': [
                'Oily T-zone (forehead, nose, chin)', 'Normal or dry cheeks',
                'Mixed pore sizes', 'Shiny in some areas, flaky in others',
                'Occasional breakouts', 'Uneven makeup application'
            ],
            'ingredients': [
                'Gentle cleansers', 'Lightweight gel moisturizers',
                'Hyaluronic Acid', 'Niacinamide', 'Clay masks (T-zone)',
                'Green Tea Extract', 'SPF'
            ],
            'avoid': [
                'One-size-fits-all products', 'Over-moisturizing oily zones',
                'Over-drying treatments', 'Skipping targeted skincare',
                'Harsh scrubs'
            ]
        },
        'sensitive': {
            'name': 'Sensitive Skin',
            'description': 'Your skin reacts easily to products.',
            'characteristics': [
                'Redness and flushing', 'Burning or stinging sensations',
                'Easily irritated by products', 'Prone to allergic reactions',
                'Often feels itchy or tight', 'Visible broken capillaries'
            ],
            'ingredients': [
                'Gentle cleansers', 'Fragrance-free moisturizers',
                'Aloe Vera', 'Colloidal Oatmeal', 'Centella Asiatica',
                'Ceramides', 'Chamomile', 'Mineral sunscreen'
            ],
            'avoid': [
                'Fragrances and dyes', 'High concentration acids',
                'Retinoids (without consultation)', 'Alcohol products',
                'Physical scrubs', 'Hot water and steam'
            ]
        },
        'acne_prone': {
            'name': 'Acne-Prone Skin',
            'description': 'Your skin frequently develops breakouts.',
            'characteristics': [
                'Frequent breakouts', 'Clogged pores and excess sebum',
                'Redness and inflammation', 'Post-acne marks and scars',
                'Shiny T-zone', 'Stress/hormone-related breakouts'
            ],
            'ingredients': [
                'Salicylic Acid', 'Benzoyl Peroxide', 'Niacinamide',
                'Retinoids', 'Sulfur treatments', 'Tea Tree Oil',
                'Oil-free moisturizers', 'Clay masks'
            ],
            'avoid': [
                'Heavy oils', 'Comedogenic ingredients',
                'Over-exfoliation', 'Skipping moisturizer',
                'Touching/picking', 'Harsh scrubs'
            ]
        }
    }

    return {'primary_type': primary_type, 'info': skin_types[primary_type]}

def get_disease_recommendations(disease_name, confidence_score):
    """Generate AI recommendations"""
    if not GEMINI_AVAILABLE:
        cleaned_disease = clean_disease_name(disease_name)
        fallback_content = f"""
        <h3>🔍 DETECTED CONDITION: {cleaned_disease}</h3>
        <p><strong>Detection Confidence:</strong> {confidence_score:.1f}%</p>
        
        <h4>⚠️ IMPORTANT NOTICE</h4>
        <p>AI recommendations are currently unavailable. Please consult a qualified dermatologist.</p>
        
        <h4>🏥 NEXT STEPS</h4>
        <p>Schedule an appointment with a dermatologist for proper diagnosis and treatment.</p>
        """
        
        return {
            'status': 'fallback',
            'content': fallback_content,
            'formatted_content': fallback_content,
            'disease_name': cleaned_disease,
            'confidence': confidence_score
        }
    
    try:
        cleaned_disease = clean_disease_name(disease_name)
        prompt = f"""You are a dermatology assistant. Provide brief guidance for: {cleaned_disease}
        
Detection Confidence: {confidence_score:.1f}%

Respond concisely:
1. Serious Issue: (Yes/No + reason)
2. Treatment: (Common remedies/ingredients)
3. Avoid: (Things to avoid)
4. Note: (When to see a doctor)

Keep under 120 words."""

        response = gemini_model.generate_content(prompt)
        
        return {
            'status': 'success',
            'content': response.text,
            'formatted_content': response.text.replace('\n', '<br>'),
            'disease_name': cleaned_disease,
            'confidence': confidence_score
        }
    except Exception as e:
        logging.error(f"AI error: {e}")
        return {
            'status': 'error',
            'message': f"Unable to generate recommendations. Please consult a healthcare professional."
        }

@app.route("/")
def home():
    return render_template('home.html')

@app.route("/disease-detection", methods=["GET", "POST"])
def disease_detection():
    if request.method == "POST":
        if "file" not in request.files or request.files["file"].filename == "":
            return render_template('disease_detection.html', error="No file selected")
        
        if disease_model is None:
            return render_template('disease_detection.html', error="Disease detection model not available")
        
        try:
            file = request.files["file"]
            
            # Validate file type
            allowed_extensions = {'png', 'jpg', 'jpeg'}
            if not ('.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
                return render_template('disease_detection.html', error="Invalid file type. Please upload PNG, JPG, or JPEG.")
            
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{secure_filename(file.filename)}"
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save and process image
            file.save(img_path)
            image = Image.open(img_path).convert("RGB")
            
            # Resize if too large (optimize for speed)
            max_size = 1024
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            input_tensor = transform(image).unsqueeze(0).to(device)
            if device.type == 'cuda':
                input_tensor = input_tensor.half()
            
            # Run inference
            with torch.no_grad():
                outputs = disease_model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, pred_idx = torch.max(probabilities, 0)
                predicted_disease = CLASS_NAMES[pred_idx.item()]
                confidence_score = confidence.item() * 100
            
            skin_type_info = session.get('skin_type_info')
            
            # Get AI recommendations
            ai_recommendations = get_disease_recommendations(predicted_disease, confidence_score)
            
            return render_template('disease_detection.html',
                                 prediction=predicted_disease,
                                 confidence=confidence_score,
                                 img_path=img_path.replace('\\', '/'),
                                 ai_recommendations=ai_recommendations,
                                 skin_type=skin_type_info)
        
        except Exception as e:
            logging.error(f"Error: {e}")
            return render_template('disease_detection.html', 
                                 error=f"Error processing image: {str(e)}")
    
    return render_template('disease_detection.html')

@app.route("/skin-type-quiz")
def skin_type_quiz():
    return render_template('skin_type_quiz.html', questions=SKIN_TYPE_QUESTIONS)

@app.route("/analyze-skin-type", methods=["POST"])
def analyze_skin_type_route():
    try:
        responses = request.json
        analysis = analyze_skin_type(responses)
        
        session['skin_type_info'] = analysis['info']
        session['skin_type'] = analysis['primary_type']
        
        return jsonify({'success': True, 'analysis': analysis})
    except Exception as e:
        logging.error(f"Error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route("/skin-type-results")
def skin_type_results():
    skin_type_info = session.get('skin_type_info')
    if not skin_type_info:
        return redirect(url_for('skin_type_quiz'))
    
    return render_template('skin_type_results.html', skin_type=skin_type_info)

@app.errorhandler(404)
def not_found(error):
    return redirect(url_for('home'))

@app.errorhandler(413)
def too_large(e):
    return render_template('disease_detection.html', error="File too large. Maximum size is 10MB."), 413

if __name__ == "__main__":
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    
    print("DermaScan Pro starting...")
    print("Routes: /, /disease-detection, /skin-type-quiz, /skin-type-results")
    print(f"Gemini AI: {'Available' if GEMINI_AVAILABLE else 'Unavailable'}")
    print(f"Disease model: {'Loaded' if disease_model else 'Not available'}")
    print(f"Device: {device}")
    
    # Disable Flask reloader for better performance
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)