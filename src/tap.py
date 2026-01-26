"""
Partie 3: Amélioration du Modèle TAP (Temporal Latent Space)
Architecture proposée: Hierarchical Temporal Latent Space avec Sparse Attention

Cette implémentation propose une amélioration du framework TAP pour mieux
gérer les dépendances à long terme en utilisant:
1. Espace latent hiérarchique (multi-échelles temporelles)
2. Sparse Attention pour les longues séquences
3. Module de mémoire externe pour les "keyframes"
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import os


# =============================================================================
# 1. MODULES DE BASE: Encodeur/Décodeur VAE
# =============================================================================

class VideoEncoder(layers.Layer):
    """
    Encodeur VAE pour projeter les frames vidéo dans l'espace latent.
    """
    def __init__(self, latent_dim, name="video_encoder", **kwargs):
        super(VideoEncoder, self).__init__(name=name, **kwargs)
        self.latent_dim = latent_dim
        
        # Réseau convolutionnel
        self.conv1 = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')
        self.conv2 = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')
        self.conv3 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')
        self.conv4 = layers.Conv2D(256, 3, strides=2, padding='same', activation='relu')
        
        self.flatten = layers.Flatten()
        
        # Paramètres de la distribution latente
        self.dense_mu = layers.Dense(latent_dim, name='z_mean')
        self.dense_log_var = layers.Dense(latent_dim, name='z_log_var')
    
    def call(self, x):
        """
        Args:
            x: Frame (batch, height, width, channels)
        Returns:
            z_mean, z_log_var: Paramètres de la distribution latente
        """
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.conv3(h)
        h = self.conv4(h)
        h = self.flatten(h)
        
        z_mean = self.dense_mu(h)
        z_log_var = self.dense_log_var(h)
        
        return z_mean, z_log_var


class VideoDecoder(layers.Layer):
    """
    Décodeur VAE pour reconstruire les frames depuis l'espace latent.
    """
    def __init__(self, output_shape, name="video_decoder", **kwargs):
        super(VideoDecoder, self).__init__(name=name, **kwargs)
        self.output_shape_target = output_shape
        
        # Calcul de la taille après convolutions
        self.start_h = output_shape[0] // 16
        self.start_w = output_shape[1] // 16
        
        self.dense = layers.Dense(self.start_h * self.start_w * 256, activation='relu')
        self.reshape = layers.Reshape((self.start_h, self.start_w, 256))
        
        self.conv1 = layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu')
        self.conv2 = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')
        self.conv3 = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')
        self.conv4 = layers.Conv2DTranspose(output_shape[2], 3, strides=2, 
                                            padding='same', activation='sigmoid')
    
    def call(self, z):
        """
        Args:
            z: Code latent (batch, latent_dim)
        Returns:
            reconstruction: Frame reconstruit (batch, height, width, channels)
        """
        h = self.dense(z)
        h = self.reshape(h)
        h = self.conv1(h)
        h = self.conv2(h)
        h = self.conv3(h)
        reconstruction = self.conv4(h)
        
        return reconstruction


# =============================================================================
# 2. SPARSE ATTENTION MECHANISM
# =============================================================================

class SparseAttention(layers.Layer):
    """
    Implémentation de Sparse Attention pour traiter efficacement de longues séquences.
    Utilise un pattern d'attention "strided" pour réduire la complexité.
    """
    def __init__(self, d_model, num_heads, stride=4, name="sparse_attention", **kwargs):
        super(SparseAttention, self).__init__(name=name, **kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.stride = stride
        self.depth = d_model // num_heads
        
        assert d_model % num_heads == 0, "d_model doit être divisible par num_heads"
        
        self.wq = layers.Dense(d_model, name='query')
        self.wk = layers.Dense(d_model, name='key')
        self.wv = layers.Dense(d_model, name='value')
        
        self.dense = layers.Dense(d_model, name='output')
    
    def split_heads(self, x, batch_size):
        """Divise la dernière dimension en (num_heads, depth)."""
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        
        # Projections linéaires
        q = self.wq(x)  # (batch, seq_len, d_model)
        k = self.wk(x)
        v = self.wv(x)
        
        # Division en têtes multiples
        q = self.split_heads(q, batch_size)  # (batch, num_heads, seq_len, depth)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        # Sparse Attention: ne considérer qu'un sous-ensemble de positions
        # Pattern: local + strided
        
        # Attention scores
        matmul_qk = tf.matmul(q, k, transpose_b=True)  # (batch, num_heads, seq_len, seq_len)
        
        # Scaling
        dk = tf.cast(self.depth, tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        # Masque sparse: garder seulement les connexions locales et "strided"
        mask = self.create_sparse_mask(seq_len)
        
        # Appliquer le masque
        scaled_attention_logits += (mask * -1e9)
        
        # Softmax
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        
        # Appliquer l'attention aux valeurs
        output = tf.matmul(attention_weights, v)  # (batch, num_heads, seq_len, depth)
        
        # Recombiner les têtes
        output = tf.transpose(output, perm=[0, 2, 1, 3])
        output = tf.reshape(output, (batch_size, -1, self.d_model))
        
        # Projection finale
        output = self.dense(output)
        
        return output
    
    def create_sparse_mask(self, seq_len):
        """
        Crée un masque sparse: connexions locales (fenêtre) + connexions "strided".
        """
        mask = tf.ones((seq_len, seq_len))
        
        # Garder les connexions locales (fenêtre de taille 5)
        local_window = 5
        for i in range(seq_len):
            start = max(0, i - local_window // 2)
            end = min(seq_len, i + local_window // 2 + 1)
            mask = tf.tensor_scatter_nd_update(
                mask,
                [[i, j] for j in range(start, end)],
                [0.0] * (end - start)
            )
        
        # Garder les connexions "strided"
        for i in range(seq_len):
            for j in range(0, seq_len, self.stride):
                mask = tf.tensor_scatter_nd_update(mask, [[i, j]], [0.0])
        
        return mask


# =============================================================================
# 3. EXTERNAL MEMORY MODULE (pour les keyframes)
# =============================================================================

class ExternalMemory(layers.Layer):
    """
    Module de mémoire externe pour stocker et récupérer des "keyframes" importants.
    Inspiré des Neural Turing Machines.
    """
    def __init__(self, memory_size, memory_dim, name="external_memory", **kwargs):
        super(ExternalMemory, self).__init__(name=name, **kwargs)
        self.memory_size = memory_size
        self.memory_dim = memory_dim
        
        # Contrôleur pour l'adressage
        self.controller = layers.Dense(memory_dim * 3, activation='tanh')
        
        # Poids d'adressage
        self.address_weights = layers.Dense(memory_size, activation='softmax')
    
    def build(self, input_shape):
        # Initialisation de la mémoire
        self.memory = self.add_weight(
            name="memory_bank",
            shape=(self.memory_size, self.memory_dim),
            initializer="glorot_uniform",
            trainable=True
        )
        super(ExternalMemory, self).build(input_shape)
    
    def call(self, query):
        """
        Args:
            query: (batch, query_dim)
        Returns:
            read_vector: (batch, memory_dim)
            write_vector: (batch, memory_dim)
        """
        batch_size = tf.shape(query)[0]
        
        # Génération des clés de lecture/écriture
        controller_output = self.controller(query)
        
        # Division en read_key, write_key, erase_vector
        read_key = controller_output[:, :self.memory_dim]
        write_key = controller_output[:, self.memory_dim:2*self.memory_dim]
        erase_vector = tf.nn.sigmoid(controller_output[:, 2*self.memory_dim:])
        
        # Adressage par similarité (content-based)
        # Normalisation
        read_key_norm = tf.nn.l2_normalize(read_key, axis=-1)
        memory_norm = tf.nn.l2_normalize(self.memory, axis=-1)
        
        # Similarité cosinus
        similarity = tf.matmul(read_key_norm, memory_norm, transpose_b=True)
        
        # Poids d'attention
        read_weights = tf.nn.softmax(similarity, axis=-1)
        
        # Lecture de la mémoire
        read_weights_expanded = tf.expand_dims(read_weights, axis=-1)
        memory_expanded = tf.expand_dims(self.memory, axis=0)
        read_vector = tf.reduce_sum(read_weights_expanded * memory_expanded, axis=1)
        
        # Écriture dans la mémoire (mise à jour)
        write_weights = tf.nn.softmax(
            tf.matmul(tf.nn.l2_normalize(write_key, axis=-1), memory_norm, transpose_b=True),
            axis=-1
        )
        
        # Vecteur de mise à jour
        write_vector = write_key
        
        return read_vector, write_weights


# =============================================================================
# 4. HIERARCHICAL TEMPORAL LATENT SPACE
# =============================================================================

class HierarchicalTemporalLayer(layers.Layer):
    """
    Couche pour gérer plusieurs échelles temporelles.
    Niveau 1: haute fréquence (transitions frame-to-frame)
    Niveau 2: moyenne fréquence (mouvements sur plusieurs frames)
    Niveau 3: basse fréquence (tendances long-terme)
    """
    def __init__(self, latent_dim, num_levels=3, name="hierarchical_temporal", **kwargs):
        super(HierarchicalTemporalLayer, self).__init__(name=name, **kwargs)
        self.latent_dim = latent_dim
        self.num_levels = num_levels
        
        # Créer un LSTM pour chaque niveau hiérarchique
        self.level_lstms = []
        for i in range(num_levels):
            self.level_lstms.append(
                layers.LSTM(latent_dim, return_sequences=True, 
                           name=f'level_{i}_lstm')
            )
        
        # Couches de fusion
        self.fusion_layers = []
        for i in range(num_levels - 1):
            self.fusion_layers.append(
                layers.Dense(latent_dim, activation='relu', name=f'fusion_{i}')
            )
        
        # Couche de sortie finale
        self.output_layer = layers.Dense(latent_dim, name='hierarchical_output')
    
    def call(self, x):
        """
        Args:
            x: (batch, seq_len, latent_dim)
        Returns:
            output: (batch, seq_len, latent_dim) avec information multi-échelle
        """
        level_outputs = []
        
        # Traitement à différentes échelles temporelles
        for i, lstm in enumerate(self.level_lstms):
            # Downsampling pour les niveaux supérieurs
            if i > 0:
                # Prendre 1 frame sur 2^i
                stride = 2 ** i
                x_downsampled = x[:, ::stride, :]
                level_output = lstm(x_downsampled)
                
                # Upsampling pour ramener à la résolution originale
                level_output = tf.repeat(level_output, stride, axis=1)
                
                # Ajuster la longueur si nécessaire
                seq_len = tf.shape(x)[1]
                level_output = level_output[:, :seq_len, :]
            else:
                level_output = lstm(x)
            
            level_outputs.append(level_output)
        
        # Fusion hiérarchique (bottom-up)
        fused = level_outputs[0]
        for i in range(1, self.num_levels):
            fused = fused + self.fusion_layers[i-1](level_outputs[i])
        
        output = self.output_layer(fused)
        
        return output


# =============================================================================
# 5. MODÈLE TAP AMÉLIORÉ COMPLET
# =============================================================================

class ImprovedTAPModel(keras.Model):
    """
    Modèle TAP amélioré avec:
    - Espace latent hiérarchique
    - Sparse Attention
    - Mémoire externe pour keyframes
    """
    def __init__(self, input_shape, latent_dim=256, memory_size=64, 
                 num_heads=8, name="improved_tap", **kwargs):
        super(ImprovedTAPModel, self).__init__(name=name, **kwargs)
        
        self.latent_dim = latent_dim
        self.input_shape_frames = input_shape
        
        # Encodeur/Décodeur VAE
        self.encoder = VideoEncoder(latent_dim)
        self.decoder = VideoDecoder(input_shape)
        
        # Module temporel hiérarchique
        self.hierarchical_temporal = HierarchicalTemporalLayer(latent_dim, num_levels=3)
        
        # Sparse Attention
        self.sparse_attention = SparseAttention(latent_dim, num_heads, stride=4)
        
        # Mémoire externe
        self.external_memory = ExternalMemory(memory_size, latent_dim)
        
        # Couche de fusion finale
        self.fusion = layers.Dense(latent_dim, activation='relu')
    
    def reparameterize(self, z_mean, z_log_var):
        """Reparameterization trick pour le VAE."""
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
    def call(self, frames, training=False):
        """
        Args:
            frames: (batch, seq_len, height, width, channels)
        Returns:
            reconstructions: (batch, seq_len, height, width, channels)
            z_mean, z_log_var: Paramètres latents
        """
        batch_size = tf.shape(frames)[0]
        seq_len = tf.shape(frames)[1]
        
        # 1. Encodage de chaque frame dans l'espace latent
        z_means = []
        z_log_vars = []
        z_samples = []
        
        for t in range(seq_len):
            frame = frames[:, t, :, :, :]
            z_mean, z_log_var = self.encoder(frame)
            z = self.reparameterize(z_mean, z_log_var)
            
            z_means.append(z_mean)
            z_log_vars.append(z_log_var)
            z_samples.append(z)
        
        # Stack: (batch, seq_len, latent_dim)
        z_sequence = tf.stack(z_samples, axis=1)
        
        # 2. Traitement temporel hiérarchique
        z_hierarchical = self.hierarchical_temporal(z_sequence)
        
        # 3. Sparse Attention sur la séquence
        z_attended = self.sparse_attention(z_hierarchical)
        
        # 4. Interaction avec la mémoire externe (pour le premier élément comme query)
        memory_query = z_attended[:, 0, :]
        memory_read, _ = self.external_memory(memory_query)
        
        # Broadcast du vecteur mémoire sur toute la séquence
        memory_read_broadcast = tf.expand_dims(memory_read, axis=1)
        memory_read_broadcast = tf.tile(memory_read_broadcast, [1, seq_len, 1])
        
        # 5. Fusion
        z_fused = self.fusion(z_attended + memory_read_broadcast)
        
        # 6. Décodage
        reconstructions = []
        for t in range(seq_len):
            z_t = z_fused[:, t, :]
            reconstruction = self.decoder(z_t)
            reconstructions.append(reconstruction)
        
        reconstructions = tf.stack(reconstructions, axis=1)
        
        # Retourner aussi les paramètres latents pour la loss
        z_mean_seq = tf.stack(z_means, axis=1)
        z_log_var_seq = tf.stack(z_log_vars, axis=1)
        
        return reconstructions, z_mean_seq, z_log_var_seq


# =============================================================================
# 6. FONCTION DE PERTE
# =============================================================================

def improved_tap_loss(y_true, y_pred, z_mean, z_log_var, kl_weight=0.0001):
    """
    Fonction de perte combinant reconstruction et régularisation KL.
    
    Args:
        y_true: Frames originaux (batch, seq_len, h, w, c)
        y_pred: Frames reconstruits (batch, seq_len, h, w, c)
        z_mean: Moyennes latentes (batch, seq_len, latent_dim)
        z_log_var: Log-variances latentes (batch, seq_len, latent_dim)
        kl_weight: Poids de la régularisation KL
    """
    # Perte de reconstruction (MSE)
    reconstruction_loss = tf.reduce_mean(tf.square(y_true - y_pred))
    
    # Perte KL divergence
    kl_loss = -0.5 * tf.reduce_mean(
        1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
    )
    
    # Perte totale
    total_loss = reconstruction_loss + kl_weight * kl_loss
    
    return total_loss, reconstruction_loss, kl_loss


# =============================================================================
# 7. SCRIPT D'ENTRAÎNEMENT ET D'ÉVALUATION
# =============================================================================

def create_moving_mnist_dataset(n_samples=1000, seq_len=20, img_size=64):
    """
    Crée un dataset synthétique similaire à Moving MNIST.
    """
    X = []
    
    for _ in range(n_samples):
        # Créer une séquence avec un objet en mouvement
        sequence = []
        x_pos = np.random.randint(10, img_size - 20)
        y_pos = np.random.randint(10, img_size - 20)
        dx = np.random.randint(-3, 4)
        dy = np.random.randint(-3, 4)
        
        for t in range(seq_len):
            frame = np.zeros((img_size, img_size, 1))
            
            # Dessiner un carré
            size = 10
            frame[y_pos:y_pos+size, x_pos:x_pos+size, 0] = 1.0
            
            # Mettre à jour la position
            x_pos += dx
            y_pos += dy
            
            # Rebond sur les bords
            if x_pos < 0 or x_pos > img_size - size:
                dx = -dx
                x_pos = np.clip(x_pos, 0, img_size - size)
            if y_pos < 0 or y_pos > img_size - size:
                dy = -dy
                y_pos = np.clip(y_pos, 0, img_size - size)
            
            sequence.append(frame)
        
        X.append(np.array(sequence))
    
    return np.array(X)


if __name__ == "__main__":
    print("=" * 70)
    print("PARTIE 3: MODÈLE TAP AMÉLIORÉ")
    print("=" * 70)
    
    # Paramètres
    IMG_SIZE = 64
    SEQ_LEN = 20
    LATENT_DIM = 128
    BATCH_SIZE = 16
    EPOCHS = 50
    
    # Création du dataset
    print("\n1. Création du dataset Moving MNIST synthétique...")
    X_train = create_moving_mnist_dataset(
        n_samples=500, 
        seq_len=SEQ_LEN, 
        img_size=IMG_SIZE
    )
    X_val = create_moving_mnist_dataset(
        n_samples=100, 
        seq_len=SEQ_LEN, 
        img_size=IMG_SIZE
    )
    
    print(f"   Forme X_train: {X_train.shape}")
    print(f"   Forme X_val: {X_val.shape}")
    
    # Construction du modèle
    print("\n2. Construction du modèle TAP amélioré...")
    model = ImprovedTAPModel(
        input_shape=(IMG_SIZE, IMG_SIZE, 1),
        latent_dim=LATENT_DIM,
        memory_size=64,
        num_heads=8
    )
    
    # Build
    model.build(input_shape=(None, SEQ_LEN, IMG_SIZE, IMG_SIZE, 1))
    print(f"   Nombre de paramètres: {model.count_params():,}")
    
    # Optimiseur
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    
    # Entraînement
    print("\n3. Entraînement du modèle...")
    
    train_losses = []
    val_losses = []
    
    for epoch in range(EPOCHS):
        print(f"\nÉpoque {epoch+1}/{EPOCHS}")
        
        # Entraînement
        epoch_loss = 0
        for i in range(0, len(X_train), BATCH_SIZE):
            batch = X_train[i:i+BATCH_SIZE]
            
            with tf.GradientTape() as tape:
                reconstructions, z_mean, z_log_var = model(batch, training=True)
                loss, recon_loss, kl_loss = improved_tap_loss(
                    batch, reconstructions, z_mean, z_log_var
                )
            
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            
            epoch_loss += loss.numpy()
        
        avg_train_loss = epoch_loss / (len(X_train) // BATCH_SIZE)
        train_losses.append(avg_train_loss)
        
        # Validation
        val_loss = 0
        for i in range(0, len(X_val), BATCH_SIZE):
            batch = X_val[i:i+BATCH_SIZE]
            reconstructions, z_mean, z_log_var = model(batch, training=False)
            loss, _, _ = improved_tap_loss(batch, reconstructions, z_mean, z_log_var)
            val_loss += loss.numpy()
        
        avg_val_loss = val_loss / (len(X_val) // BATCH_SIZE)
        val_losses.append(avg_val_loss)
        
        print(f"   Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    
    # Visualisation
    print("\n4. Visualisation des résultats...")
    
    # Prédictions
    sample = X_val[:1]
    reconstructions, _, _ = model(sample, training=False)
    
    fig, axes = plt.subplots(2, SEQ_LEN, figsize=(20, 4))
    
    for t in range(SEQ_LEN):
        # Original
        axes[0, t].imshow(sample[0, t, :, :, 0], cmap='gray')
        axes[0, t].axis('off')
        if t == 0:
            axes[0, t].set_title('Original', fontsize=8)
        
        # Reconstruction
        axes[1, t].imshow(reconstructions[0, t, :, :, 0], cmap='gray')
        axes[1, t].axis('off')
        if t == 0:
            axes[1, t].set_title('Reconstruction', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('tap_reconstruction.png', dpi=150, bbox_inches='tight')
    
    print("   Visualisation sauvegardée: 'tap_reconstruction.png'")
    
    print("\n" + "=" * 70)
    print("✓ Partie 3 terminée!")
    print("✓ Framework prêt pour le papier de recherche")
    print("=" * 70)