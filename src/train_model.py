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
DROPOUT_RATE = 0.2
L2_STRENGTH = 0.001

# -------------------------------
# Chargement du dataset MNIST
# -------------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

num_train_samples = int(len(x_train) * 0.9)
num_val_samples = len(x_train) - num_train_samples

x_val = x_train[num_train_samples:]
y_val = y_train[num_train_samples:]

x_train = x_train[:num_train_samples]
y_train = y_train[:num_train_samples]

print(f"Taille de l'ensemble d'entraînement: {len(x_train)} images")
print(f"Taille de l'ensemble de validation: {len(x_val)} images")
print(f"Taille de l'ensemble de test: {len(x_test)} images")

# Normalisation
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape pour fully-connected
x_train = x_train.reshape(len(x_train), 784)
x_val = x_val.reshape(len(x_val), 784)
x_test = x_test.reshape(len(x_test), 784)

# --- MODIFICATION POUR EXERCICE 4: Fonction pour créer le modèle avec Batch Normalization ---
def create_model_with_batchnorm(l2_strength, dropout_rate):
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,),
                           kernel_regularizer=keras.regularizers.l2(l2_strength)),
        keras.layers.BatchNormalization(), # Ajout de la couche BatchNormalization
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(10, activation='softmax')
    ])
    return model

# -------------------------------
# Lancement de l’expérience MLflow pour Batch Normalization
# -------------------------------
with mlflow.start_run(run_name="BatchNormalization_Test"):

    print(f"\n--- Démarrage de l'entraînement avec Batch Normalization ---")

    # Log des paramètres
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)
    mlflow.log_param("l2_strength", L2_STRENGTH)
    mlflow.log_param("optimizer", "adam") # Utilise Adam par défaut pour la comparaison

    # -------------------------------
    # Construction du modèle avec Batch Normalization
    # -------------------------------
    model = create_model_with_batchnorm(L2_STRENGTH, DROPOUT_RATE)

    # Compilation
    model.compile(
        optimizer='adam', # Utilise Adam pour un point de comparaison juste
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
        validation_data=(x_val, y_val)
    )

    # -------------------------------
    # Évaluation
    # -------------------------------
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Précision sur les données de test (Batch Norm): {test_acc:.4f}")

    # Log métriques dans MLflow
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_loss", test_loss)
    val_loss = history.history['val_loss'][-1]
    val_acc = history.history['val_accuracy'][-1]
    mlflow.log_metric("val_accuracy", val_acc)
    mlflow.log_metric("val_loss", val_loss)

    # -------------------------------
    # Sauvegarde du modèle
    # -------------------------------
    mlflow.keras.log_model(model, "mnist-model-ex4-batchnorm")
    print("Modèle Batch Normalization sauvegardé et loggé dans MLflow.")