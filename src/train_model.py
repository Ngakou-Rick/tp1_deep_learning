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
L2_STRENGTH = 0.001 # Utilisation du paramètre L2 de l'exercice précédent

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

# --- NOUVEAU POUR EXERCICE 3: Fonction pour créer le modèle ---
def create_model(l2_strength, dropout_rate):
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,),
                           kernel_regularizer=keras.regularizers.l2(l2_strength)),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(10, activation='softmax')
    ])
    return model

# -------------------------------
# Définition des optimiseurs à tester
# -------------------------------
optimizers_config = {
    'Adam': keras.optimizers.Adam(), # Adam par défaut
    'SGD_with_momentum': keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': keras.optimizers.RMSprop()
}

# -------------------------------
# Lancement de l’expérience MLflow pour chaque optimiseur
# -------------------------------
for opt_name, optimizer_instance in optimizers_config.items():
    with mlflow.start_run(run_name=f"Optimizer_Comparison_{opt_name}"):

        print(f"\n--- Démarrage de l'entraînement avec l'optimiseur: {opt_name} ---")

        # Log des paramètres
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("dropout_rate", DROPOUT_RATE)
        mlflow.log_param("l2_strength", L2_STRENGTH)
        mlflow.log_param("optimizer", opt_name) # Log du nom de l'optimiseur

        # -------------------------------
        # Construction du modèle pour cette exécution
        # -------------------------------
        model = create_model(L2_STRENGTH, DROPOUT_RATE)

        # Compilation avec l'optimiseur actuel
        model.compile(
            optimizer=optimizer_instance,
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
            validation_data=(x_val, y_val),
            verbose=0 # Moins verbeux pour les boucles d'entraînement
        )

        # -------------------------------
        # Évaluation
        # -------------------------------
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        print(f"Précision sur les données de test ({opt_name}): {test_acc:.4f}")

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
        mlflow.keras.log_model(model, f"mnist-model-ex3-{opt_name}")
        print(f"Modèle sauvegardé et loggé pour {opt_name} dans MLflow.")