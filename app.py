import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
from transformers import ViTForImageClassification
import mysql.connector
import datetime
import numpy as np

# Configuration
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Connexion MySQL (XAMPP par défaut)
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'pfe_medical'
}

# Paramètres IA
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224
CLASS_NAMES = ['adenocarcinoma', 'large.cell.carcinoma', 'normal', 'squamous.cell.carcinoma']
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASS_NAMES)}
NUM_CLASSES = 4

# Charger le modèle (ViT Hugging Face)
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224-in21k')
model.classifier = nn.Linear(model.config.hidden_size, NUM_CLASSES)
# Charger les poids entraînés (vous devez sauvegarder votre modèle après entraînement)
model_path = 'models/vit_lung.pth'
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    print("Modèle chargé avec succès")
else:
    print("Attention : fichier modèle non trouvé, initialisation aléatoire")
model.to(DEVICE)
model.eval()

# Transformations pour l'inférence
from torchvision import transforms
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
inference_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    """Retourne (classe_predite, confidence, probas_dict)"""
    image = Image.open(image_path).convert('RGB')
    input_tensor = inference_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = np.argmax(probabilities)
    confidence = float(probabilities[pred_idx])
    predicted_class = CLASS_NAMES[pred_idx]
    probas = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(NUM_CLASSES)}
    return predicted_class, confidence, probas

def get_db_connection():
    return mysql.connector.connect(**db_config)

# Routes pour les pages HTML
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/validate')
def validate_page():
    return render_template('validate.html')

@app.route('/history')
def history_page():
    return render_template('history.html')

# API endpoints

@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """Reçoit l'image, la sauvegarde, crée un examen 'en_attente' et retourne l'id examen"""
    if 'image' not in request.files:
        return jsonify({'error': 'Aucune image'}), 400
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Fichier invalide'}), 400
    
    # Informations patient (nom, prenom, etc.) – ici on prend en paramètres POST
    nom = request.form.get('nom', 'Inconnu')
    prenom = request.form.get('prenom', 'Patient')
    date_naissance = request.form.get('date_naissance', None)
    sexe = request.form.get('sexe', 'M')
    
    # Sauvegarde image
    filename = secure_filename(file.filename)
    # Ajouter timestamp pour éviter collisions
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_filename = f"{timestamp}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
    file.save(filepath)
    
    # Insérer patient (si nouveau) ou récupérer existant ? Pour simplifier, on crée un patient à chaque examen
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO patients (nom, prenom, date_naissance, sexe) VALUES (%s, %s, %s, %s)",
        (nom, prenom, date_naissance, sexe)
    )
    patient_id = cursor.lastrowid
    # Insérer examen
    cursor.execute(
        "INSERT INTO examens (patient_id, image_path, statut) VALUES (%s, %s, 'en_attente')",
        (patient_id, filepath)
    )
    examen_id = cursor.lastrowid
    conn.commit()
    cursor.close()
    conn.close()
    
    return jsonify({'examen_id': examen_id, 'image_url': f'/static/uploads/{saved_filename}'})

@app.route('/api/predict/<int:examen_id>', methods=['GET'])
def run_prediction(examen_id):
    """Lance la prédiction sur l'image associée à l'examen et met à jour la BDD"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT image_path FROM examens WHERE id = %s", (examen_id,))
    row = cursor.fetchone()
    if not row:
        return jsonify({'error': 'Examen introuvable'}), 404
    image_path = row[0]
    predicted_class, confidence, probas = predict_image(image_path)
    # Mise à jour de l'examen
    cursor.execute(
        "UPDATE examens SET classe_predite = %s, confidence = %s WHERE id = %s",
        (predicted_class, confidence, examen_id)
    )
    conn.commit()
    cursor.close()
    conn.close()
    return jsonify({
        'examen_id': examen_id,
        'predicted_class': predicted_class,
        'confidence': confidence,
        'probabilities': probas
    })

@app.route('/api/validate', methods=['POST'])
def validate_prediction():
    """Le médecin valide ou modifie la classe prédite, ajoute une note clinique"""
    data = request.json
    examen_id = data.get('examen_id')
    statut = data.get('statut')  # 'valide' ou 'rejete'
    classe_validee = data.get('classe_validee')
    note_clinique = data.get('note_clinique', '')
    
    conn = get_db_connection()
    cursor = conn.cursor()
    if classe_validee:
        cursor.execute(
            "UPDATE examens SET statut = %s, classe_validee = %s WHERE id = %s",
            (statut, classe_validee, examen_id)
        )
    else:
        cursor.execute(
            "UPDATE examens SET statut = %s WHERE id = %s",
            (statut, examen_id)
        )
    # Ajouter note clinique
    if note_clinique:
        cursor.execute(
            "INSERT INTO clinical_notes (examen_id, note_texte) VALUES (%s, %s)",
            (examen_id, note_clinique)
        )
    conn.commit()
    cursor.close()
    conn.close()
    return jsonify({'success': True})

@app.route('/api/annotate', methods=['POST'])
def add_annotation():
    """Ajoute une annotation manuelle (région + classe)"""
    data = request.json
    examen_id = data['examen_id']
    x, y, w, h = data['x'], data['y'], data['width'], data['height']
    classe = data['classe']
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO annotations (examen_id, coord_x, coord_y, largeur, hauteur, classe_annotee) VALUES (%s, %s, %s, %s, %s, %s)",
        (examen_id, x, y, w, h, classe)
    )
    conn.commit()
    cursor.close()
    conn.close()
    return jsonify({'success': True})

@app.route('/api/history', methods=['GET'])
def get_history():
    """Retourne la liste des examens avec infos patient, prédiction, validation"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT e.id, p.nom, p.prenom, e.date_examen, e.classe_predite, e.confidence, e.statut, e.classe_validee
        FROM examens e
        JOIN patients p ON e.patient_id = p.id
        ORDER BY e.date_examen DESC
    """)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return jsonify(rows)

@app.route('/api/examen_details/<int:examen_id>', methods=['GET'])
def get_examen_details(examen_id):
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM examens WHERE id = %s", (examen_id,))
    examen = cursor.fetchone()
    if not examen:
        return jsonify({'error': 'Examen introuvable'}), 404
    cursor.execute("SELECT note_texte, date_note FROM clinical_notes WHERE examen_id = %s ORDER BY date_note DESC", (examen_id,))
    notes = cursor.fetchall()
    cursor.execute("SELECT * FROM annotations WHERE examen_id = %s", (examen_id,))
    annotations = cursor.fetchall()
    cursor.close()
    conn.close()
    return jsonify({'examen': examen, 'notes': notes, 'annotations': annotations})

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)