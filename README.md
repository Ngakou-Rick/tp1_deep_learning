# TP4 : Segmentation d'Images avec U-Net et Expérimentations 3D

Ce projet met en œuvre une architecture U-Net pour la segmentation sémantique d'images et explore l'utilisation de convolutions 3D pour les données volumétriques. Le suivi des expérimentations est géré avec MLflow.

## Structure du Projet

```
TP4_DL_5GI_2025/
│
├── unet_segmentation.py          # Script principal U-Net
├── conv3d_experiment.py          # Expériences Conv3D
├── metrics.py                    # Métriques personnalisées (Dice, IoU)
├── utils.py                      # Utilitaires (chargement données, visualisation)
├── requirements.txt              # Dépendances Python
├── README.md                     # Cette documentation
│
├── data/                         # (Optionnel) Dossier pour les données réelles
│
└── mlruns/                       # Dossier MLflow (généré automatiquement)
```

## Instructions d'Installation

1.  **Clonez le dépôt :**
    ```bash
    git clone <url-du-repo>
    cd TP4_DL_5GI_2025
    ```

2.  **Créez un environnement virtuel (recommandé) :**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Sur Windows: venv\Scripts\activate
    ```

3.  **Installez les dépendances :**
    ```bash
    pip install -r requirements.txt
    ```

## Comment Exécuter les Expériences

### 1. Entraînement du Modèle U-Net

Ce script va générer des données factices, construire, entraîner et évaluer un modèle U-Net. Les résultats seront automatiquement enregistrés par MLflow.

```bash
python unet_segmentation.py
```

### 2. Expérience sur l'Architecture Conv3D

Ce script construit une architecture 3D simple et simule une exécution d'entraînement pour logger les paramètres et les métriques dans MLflow.

```bash
python conv3d_experiment.py
```

## Visualiser les Résultats avec MLflow

Après avoir exécuté les scripts, vous pouvez inspecter les résultats (paramètres, métriques, artefacts) en utilisant l'interface utilisateur de MLflow.

1.  **Lancez le serveur MLflow** depuis le répertoire racine du projet :
    ```bash
    mlflow ui
    ```

2.  Ouvrez votre navigateur web et allez à l'adresse `http://127.0.0.1:5000`. Vous y verrez les expériences "UNet_Medical_Segmentation" et "3D_Volumetric_Analysis" avec toutes les exécutions enregistrées.