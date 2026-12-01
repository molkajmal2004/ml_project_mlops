"""pipeline_prefect.py : orchestration du pipeline ML avec Prefect."""

import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path
from types import SimpleNamespace

from prefect import flow, get_run_logger, task

import main as m
from model_pipeline import MLFLOW_TRACKING_URI, load_model, save_model  # noqa: F401

# Étapes qualité/sécurité limitées à nos fichiers (RQ de l'atelier)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]

# Étape 06 : repo git distant
REPO_URL = "https://github.com/molkajmal2004/ml_project_mlops.git"
BRANCH = "main"
BASE_DIR = Path(__file__).resolve().parent
CLONE_DIR = BASE_DIR / "projet_clone"  # même nom que dans .gitignore

# Atelier 4 : API FastAPI (modifiables via variables d'environnement)
API_HOST = os.getenv("API_HOST", "127.0.0.1")  # mettre 0.0.0.0 pour l'ouvrir sur le réseau
API_PORT = os.getenv("API_PORT", "8000")
MLFLOW_PORT = os.getenv("MLFLOW_PORT", "5000")


def make_args(**kwargs):
    """Construit l'objet 'args' attendu par les fonctions step_* de main.py."""
    defaults = dict(data="adult.data", model="xgboost", imbalance="class_weight", input=None)
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def run(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # nosec B603
    logger.info(res.stdout)
    if res.returncode != 0:
        logger.error(res.stderr)
        raise RuntimeError(f"Échec : {' '.join(cmd)}")


# ---------------- Task : git (étape 06) ----------------
@task(name="Récupérer le projet (git)", retries=2, retry_delay_seconds=10)
def fetch_project():
    """Met à jour le projet (git pull) s'il existe déjà, sinon le clone depuis GitHub."""
    if (BASE_DIR / ".git").exists():
        run(["git", "-C", str(BASE_DIR), "pull", "--ff-only", "origin", BRANCH])
    elif (CLONE_DIR / ".git").exists():
        run(["git", "-C", str(CLONE_DIR), "pull", "--ff-only", "origin", BRANCH])
    else:
        run(["git", "clone", "-b", BRANCH, REPO_URL, str(CLONE_DIR)])


# ---------------- Tasks : code ----------------
@task(name="Installer les dépendances")
def install_dependencies():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    run([sys.executable, "-m", "black", "--line-length", "120", *FILES])


@task(name="Qualité du code")
def check_quality():
    run([sys.executable, "-m", "flake8", "--max-line-length=120", *FILES])


@task(name="Sécurité du code")
def check_security():
    run([sys.executable, "-m", "bandit", "-q", "-ll", *FILES])


@task(name="Tests unitaires")
def run_tests():
    run([sys.executable, "-m", "pytest", "-v"])


# ---------------- Tasks : données / modèle ----------------
@task(name="Préparation des données")
def prepare(args):
    m.step_prepare(args)


@task(name="Entraînement du modèle")
def train(args):
    # step_train entraîne ET sauvegarde le modèle
    m.step_train(args)


@task(name="Sauvegarder le modèle")
def save():
    # vérifie que le modèle a bien été sauvegardé par l'étape d'entraînement
    if not os.path.exists(m.MODEL_PATH):
        raise FileNotFoundError(f"Modèle introuvable : {m.MODEL_PATH}")
    get_run_logger().info("Modèle sauvegardé : %s", m.MODEL_PATH)


@task(name="Charger le modèle")
def load():
    bundle = load_model(m.MODEL_PATH)
    get_run_logger().info("Modèle chargé : %s", bundle["nom"])


@task(name="Évaluer le modèle")
def evaluate(args):
    m.step_evaluate(args)


@task(name="Prédiction")
def predict(args):
    m.step_predict(args)


# ---------------- Task : API (atelier 4) ----------------
@task(name="Lancer l'API FastAPI")
def launch_api():
    """Démarre le serveur Uvicorn (app.py). Le serveur reste actif jusqu'à Ctrl+C.

    On n'utilise pas run() : un serveur ne se termine jamais, et run() attend la fin
    de la commande avant d'afficher les logs.
    """
    logger = get_run_logger()
    if not os.path.exists(m.MODEL_PATH):
        raise FileNotFoundError(f"Modèle introuvable : {m.MODEL_PATH}. Lance d'abord : --flow train")
    cmd = [sys.executable, "-m", "uvicorn", "app:app", "--host", API_HOST, "--port", API_PORT]
    logger.info("API disponible sur http://127.0.0.1:%s/docs (Ctrl+C pour arrêter)", API_PORT)
    try:
        subprocess.run(cmd, cwd=BASE_DIR, check=False)  # nosec B603
    except KeyboardInterrupt:
        logger.info("API arrêtée.")


# ---------------- Task : MLflow (atelier 5) ----------------
@task(name="Lancer l'interface MLflow")
def launch_mlflow_ui():
    """Démarre l'interface MLflow (même base SQLite que model_pipeline.py). Ctrl+C pour arrêter."""
    logger = get_run_logger()
    cmd = [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", MLFLOW_TRACKING_URI,
        "--host", "0.0.0.0", "--port", MLFLOW_PORT,
    ]
    logger.info("MLflow disponible sur http://127.0.0.1:%s (Ctrl+C pour arrêter)", MLFLOW_PORT)
    try:
        subprocess.run(cmd, cwd=BASE_DIR, check=False)  # nosec B603
    except KeyboardInterrupt:
        logger.info("Interface MLflow arrêtée.")


# ---------------- Flows ----------------
@flow(name="git")
def git_flow():
    fetch_project()


@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow(model: str = "xgboost", imbalance: str = "class_weight"):
    args = make_args(model=model, imbalance=imbalance)
    prepare(args)
    train(args)


@flow(name="evaluate")
def evaluate_flow():
    args = make_args()
    load()
    evaluate(args)


@flow(name="predict")
def predict_flow(input_file: str):
    predict(make_args(input=input_file))


@flow(name="api")
def api_flow():
    install_dependencies()  # installe fastapi / uvicorn (listés dans requirements.txt)
    launch_api()


@flow(name="mlflow")
def mlflow_flow():
    launch_mlflow_ui()


@flow(name="all")
def all_flow(model: str = "xgboost", imbalance: str = "class_weight"):
    fetch_project()  # étape 06 : récupération du projet en premier
    code_flow()  # code avant la préparation des données
    args = make_args(model=model, imbalance=imbalance)
    prepare(args)
    train(args)
    save()
    evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        default="all",
        choices=["all", "train", "evaluate", "code", "install", "predict", "git", "api","mlflow"],
    )
    parser.add_argument("--input", help="CSV pour le flow predict")
    cli = parser.parse_args()

    if cli.flow == "predict":
        predict_flow(cli.input)
    else:
        {
            "all": all_flow,
            "train": train_flow,
            "evaluate": evaluate_flow,
            "code": code_flow,
            "install": install_flow,
            "git": git_flow,
            "api": api_flow,
            "mlflow": mlflow_flow,
        }[cli.flow]()
