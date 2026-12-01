# ml_project_mlops

Pipeline de Machine Learning automatisé avec **Prefect** et exposé via une **API FastAPI** (Ateliers 3 et 4, UP ASI : équipe MlOps, ESPRIT).

Le projet orchestre les étapes principales d'un cycle ML : récupération du code, contrôle qualité et sécurité, tests, préparation des données, entraînement, sauvegarde, évaluation et prédiction. La fonction de prédiction est ensuite exposée comme service REST.

## Structure du projet

```
ml_project/
├── main.py                 # Fonctions des étapes (prepare, train, evaluate, predict)
├── model_pipeline.py       # Fonctions du modèle (préparation, entraînement, save/load)
├── app.py                  # API REST FastAPI (route /predict)
├── pipeline_prefect.py     # Tasks et flows Prefect
├── deploiement_prefect.py  # Déploiements planifiés (1 exécution par jour)
├── test_model_pipeline.py  # Tests unitaires (pytest)
├── requirements.txt        # Dépendances Python
├── adult.data              # Jeu de données
└── artifacts/              # Modèle et graphiques générés (ignoré par git)
```

## Prérequis

- Ubuntu / WSL
- Python 3.12
- Git

## Installation

```bash
git clone https://github.com/molkajmal2004/ml_project_mlops.git
cd ml_project_mlops

python3 -m venv venv_wsl
source venv_wsl/bin/activate
pip install -r requirements.txt
```

## Tasks du pipeline

| Task | Rôle |
|---|---|
| Récupérer le projet (git) | `git pull` si le projet existe, sinon `git clone` |
| Installer les dépendances | `pip install -r requirements.txt` |
| Formatage du code | `black` |
| Qualité du code | `flake8` |
| Sécurité du code | `bandit` |
| Tests unitaires | `pytest` |
| Préparation des données | Découpage train/test et transformations |
| Entraînement du modèle | Entraînement (XGBoost, `class_weight`) |
| Sauvegarder le modèle | Vérifie la présence de `artifacts/model.joblib` |
| Charger le modèle | Recharge le modèle sauvegardé |
| Évaluer le modèle | Métriques et graphiques |
| Prédiction | Prédit sur un fichier CSV |
| Lancer l'API | Démarre FastAPI avec Uvicorn (port 8000) |

Les étapes qualité et sécurité ne ciblent que `model_pipeline.py`, `main.py` et `pipeline_prefect.py`, afin de ne pas scanner des fichiers sans rapport avec le projet.

## Flows

| Flow | Contenu |
|---|---|
| `git` | Récupération du projet |
| `install` | Installation des dépendances |
| `code` | Dépendances, format, qualité, sécurité, tests |
| `train` | Préparation des données, entraînement |
| `evaluate` | Chargement du modèle, évaluation |
| `predict` | Prédiction sur un CSV |
| `api` | Lancement de l'API FastAPI |
| `all` | git, code, préparation, entraînement, sauvegarde, évaluation |

## Lancer les flows

```bash
source venv_wsl/bin/activate

python pipeline_prefect.py --flow all
python pipeline_prefect.py --flow git
python pipeline_prefect.py --flow code
python pipeline_prefect.py --flow train
python pipeline_prefect.py --flow evaluate
python pipeline_prefect.py --flow predict --input fichier.csv
python pipeline_prefect.py --flow api
```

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

## Automatisation et planification

Le fichier `deploiement_prefect.py` enregistre des déploiements qui s'exécutent une fois par jour. Il faut 3 terminaux.

**Terminal 1 : le serveur (base de données et interface web)**

```bash
prefect server start
```

L'interface est disponible sur http://localhost:4200.

**Terminal 2 : le worker (exécute les flows)**

```bash
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py
```

**Terminal 3 : le déclencheur (lancement manuel)**

```bash
prefect deployment ls
prefect deployment run 'all/ml-pipeline-all'
prefect deployment run 'train/ml-pipeline-train'
```

| Terminal absent | Conséquence |
|---|---|
| Terminal 1 | Pas d'interface ni de coordination |
| Terminal 2 | Les flows sont enregistrés mais personne ne les exécute |
| Terminal 3 | Rien ne se déclenche manuellement |

## Tests

```bash
python -m pytest -v
```

## Qualité et sécurité

```bash
python -m black --line-length 120 model_pipeline.py main.py pipeline_prefect.py app.py
python -m flake8 --max-line-length=120 model_pipeline.py main.py pipeline_prefect.py app.py
python -m bandit -q -ll model_pipeline.py main.py pipeline_prefect.py app.py
```

## Auteur

Molka, ESPRIT, École d'Ingénieurs (GitHub : [molkajmal2004](https://github.com/molkajmal2004)).
