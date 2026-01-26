import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ==================== EXERCICE 3: RECONNAISSANCE ET DÉTECTION ====================

print("="*60)
print("EXERCICE 3: CONCEPTS DE RECONNAISSANCE ET DÉTECTION")
print("="*60)

print("""
1. SEGMENTATION D'IMAGE (U-Net)
================================

Architecture U-Net:
- Structure en forme de U avec un chemin descendant (encoder) et ascendant (decoder)
- Skip connections entre les niveaux correspondants

Output d'un modèle de segmentation:
- Contrairement à la classification qui produit une classe par image,
  la segmentation produit une classe PAR PIXEL
- Output shape: (hauteur, largeur, num_classes)
- Chaque pixel est classifié indépendamment (ex: route, voiture, piéton, ciel...)

Rôle des étapes d'upsampling dans U-Net:
- Restaurer progressivement la résolution spatiale perdue lors du downsampling
- Permet de produire une carte de segmentation à la même taille que l'image d'entrée
- Les skip connections ajoutent les détails de bas niveau perdus pendant le downsampling
- Techniques: UpSampling2D, Conv2DTranspose (transposed convolution)

Applications: Segmentation médicale, conduite autonome, traitement d'images satellite

2. DÉTECTION D'OBJETS (Bounding Boxes)
=======================================

Concept de Bounding Box:
- Rectangle englobant un objet détecté dans l'image
- Représenté par 4 coordonnées: (x, y, w, h)
  * (x, y): coordonnées du coin supérieur gauche
  * w: largeur de la boîte
  * h: hauteur de la boîte

Comment un CNN prédit les bounding boxes:
- Le réseau a DEUX têtes (multi-task learning):
  1. Classification: prédire la classe de l'objet (chat, chien, voiture...)
  2. Régression: prédire les 4 coordonnées (x, y, w, h)
  
- Architecture typique:
  * Backbone CNN: extrait les features (ex: ResNet, VGG)
  * Classification head: couche Dense avec Softmax
  * Regression head: couche Dense avec 4 sorties (coordonnées)
  
- Loss function combinée:
  * Classification loss (cross-entropy)
  * Regression loss (MSE ou Smooth L1)

Architectures populaires: YOLO, Faster R-CNN, SSD, RetinaNet

Applications: Surveillance vidéo, véhicules autonomes, comptage d'objets
""")

# ==================== EXERCICE 4: NEURAL STYLE TRANSFER ====================

print("\n" + "="*60)
print("EXERCICE 4: NEURAL STYLE TRANSFER")
print("="*60)

# Fonction pour charger et préprocesser une image
def load_and_preprocess_image(image_path, target_size=(512, 512)):
    """
    Charge et prétraite une image pour le style transfer
    """
    img = Image.open(image_path)
    img = img.resize(target_size)
    img_array = np.array(img)
    
    # Ajouter une dimension batch
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prétraitement spécifique à VGG16
    img_array = keras.applications.vgg16.preprocess_input(img_array)
    
    return img_array

def deprocess_image(processed_img):
    """
    Convertit une image prétraitée en image visualisable
    """
    x = processed_img.copy()
    if len(x.shape) == 4:
        x = np.squeeze(x, 0)
    
    # Inverser le prétraitement VGG16
    x[:, :, 0] += 103.939
    x[:, :, 1] += 116.779
    x[:, :, 2] += 123.68
    x = x[:, :, ::-1]  # BGR -> RGB
    
    x = np.clip(x, 0, 255).astype('uint8')
    return x

# Instructions pour charger les images
print("""
ÉTAPE 1: CHARGEMENT DES IMAGES
===============================

Pour exécuter ce code, vous devez fournir:
1. Une image de CONTENU (content_image): l'image dont vous voulez garder la structure
2. Une image de STYLE (style_image): l'image dont vous voulez emprunter le style artistique

Exemple:
  content_image_path = 'mon_photo.jpg'  # Votre photo
  style_image_path = 'starry_night.jpg'  # Peinture de Van Gogh

Décommentez les lignes suivantes et ajoutez vos chemins d'images:
""")

# TODO: Décommenter et ajuster ces lignes avec vos chemins d'images
# content_image = load_and_preprocess_image('path/to/content.jpg')
# style_image = load_and_preprocess_image('path/to/style.jpg')

# Pour la démonstration, créons des images aléatoires
print("\nPour la démonstration, nous utilisons des images aléatoires...")
content_image = np.random.rand(1, 512, 512, 3) * 255
style_image = np.random.rand(1, 512, 512, 3) * 255

# Prétraiter pour VGG16
content_image = keras.applications.vgg16.preprocess_input(content_image)
style_image = keras.applications.vgg16.preprocess_input(style_image)

print(f"Content image shape: {content_image.shape}")
print(f"Style image shape: {style_image.shape}")

# ÉTAPE 2: Charger le modèle VGG16 pré-entraîné
print("\n" + "="*60)
print("CHARGEMENT DU MODÈLE VGG16")
print("="*60)

vgg = keras.applications.VGG16(include_top=False, weights='imagenet')
vgg.trainable = False  # Important: le modèle VGG n'est pas entraîné ici

print("Modèle VGG16 chargé avec succès!")
print(f"Nombre de couches: {len(vgg.layers)}")

# Couches pour l'extraction de contenu et de style
content_layers = ['block5_conv2']
style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 
                'block4_conv1', 'block5_conv1']

print(f"\nCouches de contenu: {content_layers}")
print(f"Couches de style: {style_layers}")

# Fonction pour créer un extracteur de features
def create_extractor(model, style_layers, content_layers):
    """
    Crée un modèle qui extrait les activations des couches sélectionnées
    """
    # Les outputs du modèle seront les activations des couches sélectionnées
    outputs = [model.get_layer(name).output for name in style_layers + content_layers]
    return keras.Model(inputs=model.input, outputs=outputs)

extractor = create_extractor(vgg, style_layers, content_layers)

print("\nExtracteur de features créé!")
print(f"Nombre d'outputs: {len(extractor.outputs)}")

# ÉTAPE 3: Définir les fonctions de loss

print("\n" + "="*60)
print("DÉFINITION DES LOSS FUNCTIONS")
print("="*60)

print("""
RÔLE DES LOSS FUNCTIONS DANS LE STYLE TRANSFER
===============================================

1. CONTENT LOSS (Perte de Contenu):
------------------------------------
- Mesure la différence entre les features de l'image générée et l'image de contenu
- Calculée sur les couches PROFONDES du réseau (ex: block5_conv2)
- Garantit que la structure et les objets de l'image originale sont préservés
- Formule: L_content = MSE(F_generated, F_content)

2. STYLE LOSS (Perte de Style):
--------------------------------
- Mesure la différence entre les CORRÉLATIONS des features (Gram matrices)
- Calculée sur PLUSIEURS couches (du shallow au deep)
- Capture les textures, couleurs et motifs artistiques
- Ne s'intéresse PAS à la position spatiale des features
- Formule: L_style = Σ MSE(Gram(F_generated), Gram(F_style))

La Gram Matrix:
- Matrice de corrélation entre les canaux de features
- Shape: (num_filters, num_filters)
- Capture les statistiques de style sans information spatiale

3. LOSS TOTALE:
---------------
L_total = α * L_content + β * L_style + γ * L_variation

Où:
- α: poids de la loss de contenu (ex: 1.0)
- β: poids de la loss de style (ex: 100.0 - plus élevé pour plus de style)
- γ: poids de la variation totale (régularisation pour lisser l'image)

OPTIMISATION:
-------------
- On ne modifie PAS les poids du réseau VGG (frozen)
- On optimise directement les PIXELS de l'image générée
- Gradient descent sur l'image elle-même!
- Résultat: une image qui a le contenu de l'une et le style de l'autre
""")

def gram_matrix(input_tensor):
    """
    Calcule la matrice de Gram pour capturer les corrélations de style
    """
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations

def compute_content_loss(content_features, generated_features):
    """
    Calcule la loss de contenu (MSE entre les features)
    """
    return tf.reduce_mean(tf.square(content_features - generated_features))

def compute_style_loss(style_features, generated_features):
    """
    Calcule la loss de style (MSE entre les Gram matrices)
    """
    style_gram = gram_matrix(style_features)
    generated_gram = gram_matrix(generated_features)
    return tf.reduce_mean(tf.square(style_gram - generated_gram))

def compute_total_variation_loss(image):
    """
    Loss de variation totale pour lisser l'image générée
    """
    x_deltas = image[:, :, 1:, :] - image[:, :, :-1, :]
    y_deltas = image[:, 1:, :, :] - image[:, :-1, :, :]
    return tf.reduce_mean(tf.square(x_deltas)) + tf.reduce_mean(tf.square(y_deltas))

# ÉTAPE 4: Processus d'optimisation complet

print("\n" + "="*60)
print("PROCESSUS D'OPTIMISATION DU STYLE TRANSFER")
print("="*60)

class StyleTransferModel:
    """
    Classe complète pour le neural style transfer
    """
    def __init__(self, extractor, style_weight=1e4, content_weight=1e2, variation_weight=30):
        self.extractor = extractor
        self.style_weight = style_weight
        self.content_weight = content_weight
        self.variation_weight = variation_weight
        self.num_style_layers = len(style_layers)
        self.num_content_layers = len(content_layers)
        
    def extract_features(self, image):
        """Extrait les features de style et de contenu"""
        outputs = self.extractor(image)
        style_outputs = outputs[:self.num_style_layers]
        content_outputs = outputs[self.num_style_layers:]
        return style_outputs, content_outputs
    
    def compute_loss(self, generated_image, style_targets, content_targets):
        """Calcule la loss totale"""
        style_outputs, content_outputs = self.extract_features(generated_image)
        
        # Content loss
        content_loss = tf.add_n([
            compute_content_loss(content_targets[i], content_outputs[i])
            for i in range(self.num_content_layers)
        ])
        content_loss *= self.content_weight / self.num_content_layers
        
        # Style loss
        style_loss = tf.add_n([
            compute_style_loss(style_targets[i], style_outputs[i])
            for i in range(self.num_style_layers)
        ])
        style_loss *= self.style_weight / self.num_style_layers
        
        # Total variation loss
        tv_loss = compute_total_variation_loss(generated_image)
        tv_loss *= self.variation_weight
        
        total_loss = content_loss + style_loss + tv_loss
        
        return total_loss, content_loss, style_loss, tv_loss
    
    @tf.function
    def train_step(self, generated_image, style_targets, content_targets, optimizer):
        """Un pas d'optimisation"""
        with tf.GradientTape() as tape:
            total_loss, content_loss, style_loss, tv_loss = self.compute_loss(
                generated_image, style_targets, content_targets
            )
        
        gradients = tape.gradient(total_loss, generated_image)
        optimizer.apply_gradients([(gradients, generated_image)])
        
        # Clipper les valeurs de pixels
        generated_image.assign(tf.clip_by_value(generated_image, -103.939, 151.061))
        
        return total_loss, content_loss, style_loss, tv_loss

def run_style_transfer(content_path, style_path, num_iterations=1000, save_interval=100):
    """
    Fonction principale pour exécuter le style transfer
    
    Args:
        content_path: chemin vers l'image de contenu
        style_path: chemin vers l'image de style
        num_iterations: nombre d'itérations d'optimisation
        save_interval: intervalle de sauvegarde des images intermédiaires
    """
    # Charger et prétraiter les images
    content_img = load_and_preprocess_image(content_path)
    style_img = load_and_preprocess_image(style_path)
    
    # Initialiser le modèle
    model = StyleTransferModel(extractor)
    
    # Extraire les features cibles
    style_targets, _ = model.extract_features(style_img)
    _, content_targets = model.extract_features(content_img)
    
    # Initialiser l'image générée (à partir de l'image de contenu)
    generated_image = tf.Variable(content_img, dtype=tf.float32)
    
    # Optimiseur
    optimizer = tf.optimizers.Adam(learning_rate=0.02)
    
    # Boucle d'optimisation
    print(f"\nDébut de l'optimisation ({num_iterations} itérations)...")
    
    for i in range(num_iterations):
        total_loss, content_loss, style_loss, tv_loss = model.train_step(
            generated_image, style_targets, content_targets, optimizer
        )
        
        if i % 100 == 0:
            print(f"Iteration {i}/{num_iterations}")
            print(f"  Total Loss: {total_loss.numpy():.2f}")
            print(f"  Content Loss: {content_loss.numpy():.2f}")
            print(f"  Style Loss: {style_loss.numpy():.2f}")
            print(f"  TV Loss: {tv_loss.numpy():.2f}")
        
        if i % save_interval == 0:
            result_img = deprocess_image(generated_image.numpy())
            Image.fromarray(result_img).save(f'style_transfer_iteration_{i}.png')
    
    # Image finale
    final_img = deprocess_image(generated_image.numpy())
    Image.fromarray(final_img).save('style_transfer_final.png')
    print("\nStyle transfer terminé! Image sauvegardée dans 'style_transfer_final.png'")
    
    return final_img

