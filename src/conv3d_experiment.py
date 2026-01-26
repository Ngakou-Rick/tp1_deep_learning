
# Fichier: conv3d_experiment.py

import mlflow
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

def simple_conv3d_block(input_shape=(32, 32, 32, 1)):
    """Définit un bloc Conv3D simple pour la démonstration."""
    inputs = Input(input_shape)

    # Couche Conv3D : 16 filtres, noyau 3x3x3
    x = layers.Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPool3D((2, 2, 2))(x)
    
    # Deuxième bloc Conv3D
    x = layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPool3D((2, 2, 2))(x)
    
    x = layers.Flatten()(x)
    # Sortie factice (Dummy output) pour une tâche de classification
    outputs = layers.Dense(1, activation='sigmoid')(x) 
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

if __name__ == '__main__':
    # Initialiser l'expérience MLflow
    mlflow.set_experiment("3D_Volumetric_Analysis")
    
    with mlflow.start_run(run_name="Conv3D_Baseline"):
        print("Lancement de l'expérience Conv3D Baseline...")
        
        input_shape_3d = (32, 32, 32, 1)
        model_3d = simple_conv3d_block(input_shape=input_shape_3d)
        
        # Log de l'architecture
        model_config = model_3d.to_json()
        mlflow.log_dict({"model_config": model_config}, "artifacts/model_architecture.json")
        
        # Log des hyperparamètres
        mlflow.log_param("architecture", "SimpleConv3D")
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("filters_start", 16)
        mlflow.log_param("input_shape", str(input_shape_3d))
        
        # Simuler un entraînement
        print("Simulation de l'entraînement...")
        final_val_loss = 0.152
        final_val_accuracy = 0.945
        
        mlflow.log_metric("final_val_loss", final_val_loss)
        mlflow.log_metric("final_val_accuracy", final_val_accuracy)
        
        print("Suivi MLflow complet pour l'expérience du bloc 3D.")
        print("Pour visualiser les résultats, exécutez 'mlflow ui' dans votre terminal.")