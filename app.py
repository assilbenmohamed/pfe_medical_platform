import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template, send_from_directory, session, redirect, url_for, flash
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
from transformers import ViTForImageClassification
import mysql.connector
import datetime
import numpy as np

# Configuration
app = Flask(__name__)
app.secret_key = 'votre_cle_secrete_tres_longue_et_aleatoire'  # À changer en production
CORS(app)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Connexion MySQL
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
NUM_CLASSES = 4

# Modèle (même code qu'avant)
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224-in21k')
model.classifier = nn.Linear(model.config.hidden_size, NUM_CLASSES)
model_path = 'models/vit_lung.pth'
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    print("Modèle chargé avec succès")
else:
    print("Attention : fichier modèle non trouvé, initialisation aléatoire")
model.to(DEVICE)
model.eval()

# Transformations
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

# ------------------ Routes d'authentification ------------------
@app.route('/')
def index():
    # Page d'accueil (landing) si non connecté
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        full_name = request.form['full_name']
        specialty = request.form['specialty']
        
        hashed_pw = generate_password_hash(password)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, email, password_hash, full_name, specialty) VALUES (%s, %s, %s, %s, %s)",
                (username, email, hashed_pw, full_name, specialty)
            )
            conn.commit()
            flash('Compte créé avec succès ! Veuillez vous connecter.', 'success')
            return redirect(url_for('login'))
        except mysql.connector.IntegrityError:
            flash('Nom d\'utilisateur ou email déjà utilisé.', 'danger')
        finally:
            cursor.close()
            conn.close()
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['full_name'] = user['full_name']
            flash(f'Bonjour {user["full_name"]}, vous êtes connecté.', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Identifiants incorrects.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Vous êtes déconnecté.', 'info')
    return redirect(url_for('index'))

# ------------------ Routes protégées (nécessitent connexion) ------------------
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Veuillez vous connecter pour accéder à cette page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/upload')
@login_required
def upload_page():
    return render_template('upload.html')

@app.route('/predict')
@login_required
def predict_page():
    return render_template('predict.html')

@app.route('/validate')
@login_required
def validate_page():
    return render_template('validate.html')

@app.route('/history')
@login_required
def history_page():
    return render_template('history.html')

# ------------------ API (inchangées mais avec session optionnelle) ------------------
# Toutes les API /api/* restent identiques, sauf qu'on peut éventuellement associer l'examen à l'utilisateur connecté.
# Pour simplifier, on garde les mêmes, mais on pourrait ajouter user_id dans examens.
# Je les conserve à l'identique.

@app.route('/api/upload_image', methods=['POST'])
@login_required
def upload_image():
    # ... (identique à avant, mais on peut associer user_id si on ajoute colonne user_id dans examens)
    # Pour l'instant, on garde le code précédent
    if 'image' not in request.files:
        return jsonify({'error': 'Aucune image'}), 400
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Fichier invalide'}), 400
    
    nom = request.form.get('nom', 'Inconnu')
    prenom = request.form.get('prenom', 'Patient')
    date_naissance = request.form.get('date_naissance', None)
    sexe = request.form.get('sexe', 'M')
    
    filename = secure_filename(file.filename)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_filename = f"{timestamp}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
    file.save(filepath)
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO patients (nom, prenom, date_naissance, sexe) VALUES (%s, %s, %s, %s)",
        (nom, prenom, date_naissance, sexe)
    )
    patient_id = cursor.lastrowid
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
@login_required
def run_prediction(examen_id):
    # identique
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT image_path FROM examens WHERE id = %s", (examen_id,))
    row = cursor.fetchone()
    if not row:
        return jsonify({'error': 'Examen introuvable'}), 404
    image_path = row[0]
    predicted_class, confidence, probas = predict_image(image_path)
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
@login_required
def validate_prediction():
    # identique
    data = request.json
    examen_id = data.get('examen_id')
    statut = data.get('statut')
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
@login_required
def add_annotation():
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
@login_required
def get_history():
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
@login_required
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