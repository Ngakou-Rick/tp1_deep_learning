import tensorflow as tf
from tensorflow import keras
import numpy as np
import mlflow
import mlflow.tensorflow

# -------------------------------
# Paramètres
# -------------------------------
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2 # Sera modifié plus tard pour l'Exercice 2

# -------------------------------
# Chargement du dataset MNIST
# -------------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# --- MODIFICATION POUR EXERCICE 1: Création des ensembles de validation ---
# Utilisation de 90% pour l'entraînement et 10% pour la validation (dev)
num_train_samples = int(len(x_train) * 0.9) # 90% pour l'entraînement
num_val_samples = len(x_train) - num_train_samples # 10% pour la validation

x_val = x_train[num_train_samples:]
y_val = y_train[num_train_samples:]

x_train = x_train[:num_train_samples]
y_train = y_train[:num_train_samples]

print(f"Taille de l'ensemble d'entraînement: {len(x_train)} images")
print(f"Taille de l'ensemble de validation: {len(x_val)} images")
print(f"Taille de l'ensemble de test: {len(x_test)} images")
# ------------------------------------------------------------------------

# Normalisation
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0 # Normaliser aussi l'ensemble de validation
x_test = x_test.astype("float32") / 255.0

# Reshape pour fully-connected
x_train = x_train.reshape(len(x_train), 784)
x_val = x_val.reshape(len(x_val), 784) # Reshape aussi l'ensemble de validation
x_test = x_test.reshape(len(x_test), 784)

# -------------------------------
# Lancement de l’expérience MLflow
# -------------------------------
with mlflow.start_run(run_name="Bias_Variance_Analysis"): # Ajout d'un nom de run

    # Log des paramètres
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("dropout_rate", DROPOUT_RATE) # Sera mis à jour plus tard

    # -------------------------------
    # Construction du modèle
    # -------------------------------
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(10, activation='softmax')
    ])

    # Compilation
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # -------------------------------
    # Entraînement
    # -------------------------------
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        # --- MODIFICATION POUR EXERCICE 1: Utilisation de validation_data ---
        validation_data=(x_val, y_val) # Utilise l'ensemble de validation créé
        # ------------------------------------------------------------------------
    )

    # -------------------------------
    # Évaluation
    # -------------------------------
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Précision sur les données de test: {test_acc:.4f}")

    # Log métriques dans MLflow
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_loss", test_loss)

    # --- NOUVEAU POUR EXERCICE 1: Log de la performance de validation ---
    val_loss = history.history['val_loss'][-1]
    val_acc = history.history['val_accuracy'][-1]
    mlflow.log_metric("val_accuracy", val_acc)
    mlflow.log_metric("val_loss", val_loss)
    # -------------------------------------------------------------------

    # -------------------------------
    # Sauvegarde du modèle
    # -------------------------------
    mlflow.keras.log_model(model, "mnist-model-ex1") # Changement de nom pour cette expérience
    print("Modèle sauvegardé et loggé dans MLflow.")