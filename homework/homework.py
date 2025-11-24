# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando PCA. El PCA usa todas las componentes.
# - Estandariza la matriz de entrada.
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una maquina de vectores de soporte (svm).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#

# flake8: noqa: E501
import gzip
import json
import pickle
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset: remove ID, rename target, drop NaN, filter invalid categories."""
    return (df.drop(columns="ID")
            .rename(columns={"default payment next month": "default"})
            .dropna()
            .query("EDUCATION != 0 & MARRIAGE != 0")
            .assign(EDUCATION=lambda x: x.EDUCATION.clip(upper=4)))


def build_pipeline() -> Pipeline:
    """Build ML pipeline: OneHot + Scale → PCA → SelectKBest → SVM."""
    cat_features = ["SEX", "EDUCATION", "MARRIAGE"]
    num_features = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
                    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
                    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
    
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", StandardScaler(), num_features)
    ])
    
    return Pipeline([
        ("preprocessor", preprocessor),
        ("pca", PCA()),
        ("feature_selector", SelectKBest(f_classif)),
        ("classifier", SVC(random_state=42))
    ])


def optimize_hyperparameters(pipeline: Pipeline, X_train: pd.DataFrame, 
                            y_train: pd.Series) -> GridSearchCV:
    """Optimize hyperparameters using 10-fold CV with balanced_accuracy."""
    param_grid = {
        "pca__n_components": [20, 21],
        "feature_selector__k": [12],
        "classifier__C": [0.8, 1.0],
        "classifier__kernel": ["rbf"],
        "classifier__gamma": [0.099, 0.1]
    }
    
    grid_search = GridSearchCV(pipeline, param_grid, cv=10, scoring="balanced_accuracy",
                              n_jobs=-1, verbose=2, refit=True)
    grid_search.fit(X_train, y_train)
    
    print(f"\n{'='*70}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"{'='*70}\n")
    
    return grid_search


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series, dataset_name: str) -> dict:
    """Calculate precision, balanced_accuracy, recall, and f1_score."""
    return {
        "type": "metrics",
        "dataset": dataset_name,
        "precision": float(precision_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred))
    }


def calculate_confusion_matrix(y_true: pd.Series, y_pred: pd.Series, dataset_name: str) -> dict:
    """Calculate confusion matrix with true/predicted labels."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "type": "cm_matrix",
        "dataset": dataset_name,
        "true_0": {"predicted_0": int(tn), "predicted_1": int(fp)},
        "true_1": {"predicted_0": int(fn), "predicted_1": int(tp)}
    }


def save_model(model, filepath: str = "files/models/model.pkl.gz") -> None:
    """Save model with gzip compression."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(filepath, "wb") as f:
        pickle.dump(model, f)



def save_metrics(metrics_list: list, filepath: str = "files/output/metrics.json") -> None:
    """Save metrics as JSON Lines format."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        for metric in metrics_list:
            f.write(json.dumps(metric) + "\n")





def main():
    """Execute complete ML pipeline."""
    # Load and clean data
    train = clean_dataset(pd.read_csv("files/input/train_data.csv.zip"))
    test = clean_dataset(pd.read_csv("files/input/test_data.csv.zip"))
    
    X_train, y_train = train.drop(columns="default"), train["default"]
    X_test, y_test = test.drop(columns="default"), test["default"]
    
    print(f"Training: {len(train)} samples | Test: {len(test)} samples")
    
    # Build and optimize pipeline
    pipeline = build_pipeline()
    best_model = optimize_hyperparameters(pipeline, X_train, y_train)
    
    # Save model
    save_model(best_model)
    
    # Calculate and save metrics
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    
    train_metrics = calculate_metrics(y_train, y_train_pred, "train")
    test_metrics = calculate_metrics(y_test, y_test_pred, "test")
    train_cm = calculate_confusion_matrix(y_train, y_train_pred, "train")
    test_cm = calculate_confusion_matrix(y_test, y_test_pred, "test")
    
    save_metrics([train_metrics, test_metrics, train_cm, test_cm])


if __name__ == "__main__":
    main()