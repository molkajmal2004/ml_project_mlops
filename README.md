# Gestion des Absences — ISIMS Sfax

Application web de gestion des absences étudiantes développée dans le cadre d'un stage à l'ISIMS Sfax (Institut Supérieur d'Informatique et de Multimédia de Sfax).

## 📋 Présentation

L'application permet aux enseignants et administrateurs de gérer les absences des étudiants : saisie, consultation, justification, génération de rapports, avec une gestion complète multi-années universitaires.

**Fonctionnalités principales :**
- Gestion des utilisateurs (admin / enseignant) avec authentification sécurisée et 2FA
- Gestion des étudiants, classes, matières, programmes et affectations, sur plusieurs années universitaires
- Saisie et suivi des absences, avec durée automatique selon la matière
- Système de justificatif d'absence en ligne (lien sécurisé envoyé par email, upload de preuve, validation admin)
- Escalade automatique en cas d'absences répétées non justifiées
- Tableau de bord avec statistiques et graphiques
- Export des rapports au format PDF et Excel
- Chatbot d'assistance intégré

## 🛠️ Stack technique

- **Backend** : Python 3.10+, Flask, SQLAlchemy
- **Base de données** : SQLite
- **Frontend** : HTML5, CSS3, Bootstrap 5, Jinja2
- **Emails** : Brevo (API transactionnelle)
- **Sécurité** : Flask-Login, Flask-WTF (CSRF), Flask-Limiter (rate limiting), authentification à deux facteurs

## 🚀 Installation

### Prérequis
- Python 3.10 ou supérieur
- pip

### Étapes

1. **Cloner le dépôt**
```bash
git clone <url-du-depot>
cd projet_absences
```

2. **Créer et activer un environnement virtuel**
```bash
python -m venv venv
```
Sur Windows :
```bash
venv\Scripts\activate
```
Sur macOS/Linux :
```bash
source venv/bin/activate
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

4. **Configurer les variables d'environnement**

Créer un fichier `.env` à la racine du projet avec le contenu suivant :
```
SECRET_KEY=votre_cle_secrete_generee
GROQ_API_KEY=votre_cle_api_groq
BREVO_API_KEY=votre_cle_api_brevo
BREVO_EMAIL_EXPEDITEUR=votre_adresse_expediteur_validee
```

Pour générer une `SECRET_KEY` aléatoire :
```python
import secrets
print(secrets.token_hex(16))
```

5. **Lancer l'application**
```bash
python app.py
```

L'application est accessible à l'adresse : `http://127.0.0.1:5000`

## 📁 Structure du projet

```
projet_absences/
├── app.py                  # Point d'entrée Flask, toutes les routes
├── models.py                # Modèles SQLAlchemy
├── requirements.txt          # Dépendances Python
├── .env                      # Variables d'environnement (non versionné)
├── templates/                 # Templates Jinja2
├── static/
│   └── css/style.css          # Feuille de style principale
├── uploads_justificatifs/      # Fichiers uploadés (non versionné)
├── backups/                    # Sauvegardes automatiques de la base (non versionné)
└── instance/
    └── absences.db              # Base de données SQLite
```

## 🔐 Compte de test

Après le premier lancement, un compte administrateur peut être créé via la route `/register` (nécessite d'être déjà connecté en tant qu'admin, ou de créer le premier compte directement en base).

## 📖 Documentation complémentaire

Pour plus de détails sur l'architecture, les choix de conception et le manuel d'utilisation, se référer au rapport de stage.

## 👤 Auteur

Projet réalisé dans le cadre d'un stage de fin d'études — 2ème année cycle ingénieur.


## API REST (Atelier 4 : FastAPI)

L'API expose la fonction de prédiction `predict_new()` : elle prédit si une personne a un gain en capital (`has_capital_gain`).

### Prérequis
Le modèle et le préprocesseur doivent exister dans `artifacts/` :
```bash
python main.py --step prepare
python main.py --step train
```

### Lancer l'API
```bash
# Option 1 : directement
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# Option 2 : via Prefect
python pipeline_prefect.py --flow api
```

Documentation interactive (Swagger) : http://127.0.0.1:8000/docs

### Exemple de requête
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 39,
    "workclass": "State-gov",
    "education_num": 13,
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "hours_per_week": 40,
    "native_country": "United-States",
    "income": "<=50K"
  }'
```

Réponse :
```json
{"prediction": 0, "probabilite": 0.1234}
```

### Dépannage
- **503 « Modèle non chargé »** : vérifier que `artifacts/model.joblib` et `artifacts/preprocess.joblib` existent.
- **422** : un champ obligatoire (`age`, `education_num`, `hours_per_week`) manque ou n'est pas un nombre.

