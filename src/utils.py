# Fichier: utils.py

import numpy as np
import matplotlib.pyplot as plt

def load_dummy_data(num_samples=100, img_size=128, num_classes=1):
    """
    Génère un jeu de données factice pour la segmentation.
    Crée des images avec un cercle ou un carré simple comme masque.
    """
    print(f"Génération de {num_samples} échantillons de données factices...")
    
    X = np.zeros((num_samples, img_size, img_size, 1), dtype=np.float32)
    Y = np.zeros((num_samples, img_size, img_size, 1), dtype=np.float32)

    for i in range(num_samples):
        # Créer une forme simple (carré ou cercle)
        center_x, center_y = np.random.randint(20, img_size - 20, 2)
        size = np.random.randint(10, img_size // 4)
        
        # Décider aléatoirement de la forme
        if np.random.rand() > 0.5:
            # Carré
            Y[i, center_y-size:center_y+size, center_x-size:center_x+size, 0] = 1
        else:
            # Cercle
            y_coords, x_coords = np.ogrid[:img_size, :img_size]
            mask = (x_coords - center_x)**2 + (y_coords - center_y)**2 <= size**2
            Y[i, mask] = 1
            
        # Créer l'image en ajoutant du bruit au masque
        X[i] = Y[i] + np.random.normal(0, 0.1, (img_size, img_size, 1))
        X[i] = np.clip(X[i], 0, 1) # S'assurer que les valeurs restent dans [0, 1]

    print("Données générées avec succès.")
    return X, Y

def visualize_predictions(image, true_mask, predicted_mask, title="Prédiction vs. Vérité"):
    """
    Affiche l'image d'entrée, le masque réel et le masque prédit.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Image d'entrée
    ax1.imshow(image.squeeze(), cmap='gray')
    ax1.set_title("Image d'Entrée")
    ax1.axis('off')

    # Masque Réel
    ax2.imshow(true_mask.squeeze(), cmap='gray')
    ax2.set_title("Masque Réel (Vérité)")
    ax2.axis('off')

    # Masque Prédit
    # On applique un seuil à 0.5 car la sortie du modèle est une probabilité
    predicted_mask_thresholded = (predicted_mask.squeeze() > 0.5).astype(np.uint8)
    ax3.imshow(predicted_mask_thresholded, cmap='gray')
    ax3.set_title("Masque Prédit")
    ax3.axis('off')

    plt.suptitle(title)
    plt.show()