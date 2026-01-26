import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# Exercise 1: Implementation d'une couche d'Attention personnalisée
# =============================================================================

class SimpleAttention(layers.Layer):
    """
    Couche d'attention simple qui calcule un vecteur de contexte pondéré
    à partir d'une séquence d'entrée.
    """
    def __init__(self, **kwargs):
        super(SimpleAttention, self).__init__(**kwargs)
    
    def build(self, input_shape):
        # input_shape est (batch_size, seq_len, hidden_dim)
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super(SimpleAttention, self).build(input_shape)
    
    def call(self, x):
        """
        Args:
            x: Tensor de forme (batch_size, seq_len, hidden_dim)
        
        Returns:
            context_vector: Tensor de forme (batch_size, hidden_dim)
            alignment_weights: Tensor de forme (batch_size, seq_len)
        """
        # Calcul des scores d'attention
        # e_t = tanh(W * h_t + b)
        # Shape: (batch_size, seq_len, 1)
        score = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        
        # Aplatir pour obtenir (batch_size, seq_len)
        score = tf.squeeze(score, axis=-1)
        
        # Application de Softmax pour obtenir les poids d'alignement
        # Shape: (batch_size, seq_len)
        alignment_weights = tf.nn.softmax(score, axis=1)
        
        # Expansion pour la multiplication
        # Shape: (batch_size, seq_len, 1)
        alignment_weights_expanded = tf.expand_dims(alignment_weights, axis=-1)
        
        # Calcul du vecteur de contexte (somme pondérée)
        # Shape: (batch_size, hidden_dim)
        context_vector = tf.reduce_sum(alignment_weights_expanded * x, axis=1)
        
        return context_vector, alignment_weights


# =============================================================================
# Modèle complet: Input -> GRU -> SimpleAttention -> Dense
# =============================================================================

def build_gru_attention_model(seq_len, input_dim, gru_units=64, num_classes=3):
    """
    Construit un modèle avec GRU et mécanisme d'attention.
    
    Args:
        seq_len: Longueur de la séquence
        input_dim: Dimension des features d'entrée
        gru_units: Nombre d'unités dans le GRU
        num_classes: Nombre de classes pour la classification
    
    Returns:
        model: Modèle Keras compilé
    """
    # Entrée
    inputs = layers.Input(shape=(seq_len, input_dim), name="input_sequence")
    
    # Couche GRU avec return_sequences=True pour obtenir tous les états cachés
    gru_output = layers.GRU(
        gru_units,
        return_sequences=True,
        name="gru_layer"
    )(inputs)
    
    # Couche d'attention personnalisée
    context_vector, alignment_weights = SimpleAttention(name="attention")(gru_output)
    
    # Couche Dense pour la classification
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(context_vector)
    
    # Construction du modèle
    model = keras.Model(inputs=inputs, outputs=outputs, name="GRU_Attention_Model")
    
    return model


# =============================================================================
# Fonction pour visualiser les poids d'attention
# =============================================================================

class AttentionVisualizationModel(keras.Model):
    """
    Modèle wrapper pour extraire et visualiser les poids d'attention.
    """
    def __init__(self, base_model):
        super(AttentionVisualizationModel, self).__init__()
        self.base_model = base_model
        
        # Extraire la couche d'attention
        self.attention_layer = None
        for layer in base_model.layers:
            if isinstance(layer, SimpleAttention):
                self.attention_layer = layer
                break
    
    def call(self, inputs):
        # Forward pass à travers le GRU
        x = inputs
        for layer in self.base_model.layers:
            if isinstance(layer, SimpleAttention):
                context_vector, alignment_weights = layer(x)
                return context_vector, alignment_weights
            elif layer.name != "output":
                x = layer(x)
        return x, None


# =============================================================================
# Exemple d'utilisation et test
# =============================================================================

if __name__ == "__main__":
    # Paramètres
    SEQ_LEN = 10
    INPUT_DIM = 5
    GRU_UNITS = 32
    NUM_CLASSES = 3
    BATCH_SIZE = 16
    
    print("=" * 70)
    print("CONSTRUCTION DU MODÈLE GRU-ATTENTION")
    print("=" * 70)
    
    # Construction du modèle
    model = build_gru_attention_model(
        seq_len=SEQ_LEN,
        input_dim=INPUT_DIM,
        gru_units=GRU_UNITS,
        num_classes=NUM_CLASSES
    )
    
    # Compilation
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Affichage de l'architecture
    model.summary()
    
    # Génération de données synthétiques pour le test
    print("\n" + "=" * 70)
    print("TEST AVEC DONNÉES SYNTHÉTIQUES")
    print("=" * 70)
    
    X_test = np.random.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM).astype(np.float32)
    y_test = np.random.randint(0, NUM_CLASSES, size=(BATCH_SIZE,))
    
    # Prédiction
    predictions = model.predict(X_test, verbose=0)
    print(f"\nForme des prédictions: {predictions.shape}")
    print(f"Exemple de prédictions (3 premières):\n{predictions[:3]}")
    
    # Visualisation des poids d'attention
    print("\n" + "=" * 70)
    print("VISUALISATION DES POIDS D'ATTENTION")
    print("=" * 70)
    
    # Créer un modèle pour extraire les poids d'attention
    gru_layer = model.get_layer("gru_layer")
    attention_layer = model.get_layer("attention")
    
    # Forward pass pour obtenir les sorties du GRU
    gru_output = gru_layer(X_test[:3])
    
    # Obtenir les poids d'attention
    _, attention_weights = attention_layer(gru_output)
    
    # Visualisation
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    for i in range(3):
        ax = axes[i]
        weights = attention_weights[i].numpy()
        
        ax.bar(range(SEQ_LEN), weights, alpha=0.7, color='steelblue')
        ax.set_xlabel('Position dans la séquence')
        ax.set_ylabel('Poids d\'attention')
        ax.set_title(f'Poids d\'attention - Échantillon {i+1}')
        ax.set_ylim([0, max(weights) * 1.2])
        ax.grid(True, alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for j, w in enumerate(weights):
            ax.text(j, w + 0.01, f'{w:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('attention_weights_visualization.png', dpi=150, bbox_inches='tight')
    print("\nVisualisation sauvegardée: 'attention_weights_visualization.png'")
    
    # Statistiques sur les poids
    print(f"\nStatistiques des poids d'attention:")
    print(f"  - Moyenne: {np.mean(attention_weights.numpy()):.4f}")
    print(f"  - Écart-type: {np.std(attention_weights.numpy()):.4f}")
    print(f"  - Min: {np.min(attention_weights.numpy()):.4f}")
    print(f"  - Max: {np.max(attention_weights.numpy()):.4f}")
    
    print("\n" + "=" * 70)
    print("✓ Implémentation terminée avec succès!")
    print("=" * 70)