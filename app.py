"""app.py : API REST (FastAPI) qui expose la fonction de prédiction (Atelier 4).

Lancer :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
ou via Prefect :
    python pipeline_prefect.py --flow api

Documentation interactive (Swagger) : http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# L'import de model_pipeline est obligatoire : le préprocesseur contient la classe
# personnalisée Ecreteur, que joblib ne peut recharger que si elle est importable.
from model_pipeline import load_model, predict_new

# --------------------------------------------------------------------------- #
# Chemins (relatifs à ce fichier : l'API marche quel que soit le dossier de lancement)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
PREPROCESS_PATH = ARTIFACTS / "preprocess.joblib"

# --------------------------------------------------------------------------- #
# Chargement unique au démarrage (le "cuisinier" et le "commis" arrivent le matin)
# --------------------------------------------------------------------------- #
bundle = None
preprocess = None
load_error = None
try:
    bundle = load_model(str(MODEL_PATH))  # dict : {modele, seuil, nom, desequilibre}
    preprocess = joblib.load(PREPROCESS_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as exc:
    load_error = str(exc)
    print(f"Échec du chargement du modèle : {load_error}")

app = FastAPI(
    title="API de prédiction : has_capital_gain (base Adult)",
    description="Expose la fonction predict_new() du pipeline ML sous forme de service REST.",
    version="1.0.0",
)


# --------------------------------------------------------------------------- #
# Format de la requête (le "formulaire de commande")
# --------------------------------------------------------------------------- #
class Features(BaseModel):
    """Caractéristiques d'une personne (mêmes colonnes que adult.data, noms avec _)."""

    # Obligatoires : le préprocesseur n'a pas d'imputation pour les nombres
    age: float
    education_num: float
    hours_per_week: float
    # Optionnels : si absents, le préprocesseur met la valeur la plus fréquente
    workclass: Optional[str] = None
    marital_status: Optional[str] = None
    occupation: Optional[str] = None
    relationship: Optional[str] = None
    race: Optional[str] = None
    sex: Optional[str] = None  # "Male" ou "Female"
    native_country: Optional[str] = None
    income: Optional[str] = None  # ">50K" ou "<=50K"

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
                    "income": "<=50K",
                }
            ]
        }
    }


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def health():
    """Vérifie que l'API tourne et que le modèle est chargé."""
    return {"status": "ok" if bundle is not None else "modèle non chargé", "modele": bundle["nom"] if bundle else None}


@app.post("/predict")
def predict(features: Features):
    """Prédit si la personne a un gain en capital (1) ou non (0).

    Args:
        features: caractéristiques de la personne (JSON).

    Returns:
        dict : {"prediction": 0 ou 1, "probabilite": float}

    Raises:
        HTTPException: 503 si le modèle n'est pas chargé, 500 si la prédiction échoue.
    """
    if bundle is None or preprocess is None:
        raise HTTPException(status_code=503, detail=f"Modèle non chargé : {load_error}")

    try:
        # None -> NaN : c'est ce que le préprocesseur (SimpleImputer) comprend comme "valeur manquante"
        donnees = {k: (np.nan if v is None else v) for k, v in features.model_dump().items()}
        resultat = predict_new(pd.DataFrame([donnees]), preprocess, bundle)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur pendant la prédiction : {exc}") from exc

    return {
        "prediction": int(resultat["prediction"].iloc[0]),
        "probabilite": round(float(resultat["probabilite"].iloc[0]), 4),
    }
