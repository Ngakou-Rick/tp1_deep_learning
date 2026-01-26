# Fichier: unet_segmentation.py

import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, Model, Input
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.keras

# Importer les modules personnalisés
from utils import load_dummy_data, visualize_predictions
from metrics import dice_coeff, iou_metric, dice_loss

# --- Définition de l'architecture U-Net ---
def conv_block(input_tensor, num_filters):
    x = layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def build_unet(input_shape=(128, 128, 1)):
    inputs = Input(input_shape)
    
    # Encodeur
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    # Pont
    b = conv_block(p3, 256)
    
    # Décodeur
    u1 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(b)
    u1 = layers.Concatenate()([u1, c3])
    d1 = conv_block(u1, 128)
    
    u2 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(d1)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)

    u3 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(d2)
    u3 = layers.Concatenate()([u3, c1])
    d3 = conv_block(u3, 32)
    
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(d3)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    return model

# --- Script Principal ---
if __name__ == "__main__":
    # Paramètres de l'expérience
    IMG_SIZE = 128
    BATCH_SIZE = 8
    EPOCHS = 10
    
    # 1. Charger et préparer les données
    X, Y = load_dummy_data(num_samples=200, img_size=IMG_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
    
    # 2. Démarrer une expérience MLflow
    mlflow.set_experiment("UNet_Medical_Segmentation")
    
    with mlflow.start_run() as run:
        print("Run ID:", run.info.run_id)
        
        # Log des paramètres
        mlflow.log_param("image_size", IMG_SIZE)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("loss_function", "dice_loss")

        # 3. Construire le modèle
        model = build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1))
        
        # 4. Compiler le modèle avec la perte et les métriques personnalisées
        model.compile(optimizer='adam', 
                      loss=dice_loss, 
                      metrics=['accuracy', dice_coeff, iou_metric])
        
        print("Début de l'entraînement du modèle U-Net...")
        
        # Activer le logging automatique de Keras pour MLflow
        mlflow.keras.autolog()
        
        # 5. Entraîner le modèle
        history = model.fit(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=(X_val, y_val)
        )
        
        print("Entraînement terminé.")
        
        # 6. Évaluer et visualiser les résultats
        print("Évaluation du modèle sur les données de validation...")
        val_metrics = model.evaluate(X_val, y_val)
        print(f"Validation Dice Coeff: {val_metrics[2]:.4f}")
        print(f"Validation IoU: {val_metrics[3]:.4f}")
        
        # Visualiser une prédiction
        sample_idx = np.random.randint(0, len(X_val))
        predicted_mask = model.predict(X_val[sample_idx:sample_idx+1])
        visualize_predictions(
            X_val[sample_idx], 
            y_val[sample_idx], 
            predicted_mask[0],
            title=f"Exemple de Prédiction (Échantillon {sample_idx})"
        )
        
        # Sauvegarder le modèle
        model.save("unet_segmentation_model.h5")
        mlflow.log_artifact("unet_segmentation_model.h5")

