import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
from datetime import datetime

# =============================================================================
# Génération de données synthétiques - Combinaison d'ondes sinusoïdales
# =============================================================================

def generate_synthetic_timeseries(n_samples=1000, seq_len=100, 
                                   forecast_horizon=20, n_features=1):
    """
    Génère des séries temporelles synthétiques avec tendances long-terme.
    Combinaison de plusieurs ondes sinusoïdales avec différentes fréquences.
    
    Args:
        n_samples: Nombre d'échantillons
        seq_len: Longueur de la séquence d'entrée
        forecast_horizon: Horizon de prédiction
        n_features: Nombre de features
    
    Returns:
        X: Séquences d'entrée (n_samples, seq_len, n_features)
        y: Séquences cibles (n_samples, forecast_horizon, n_features)
    """
    X = []
    y = []
    
    for i in range(n_samples):
        # Paramètres aléatoires pour les ondes
        amplitude1 = np.random.uniform(0.5, 2.0)
        amplitude2 = np.random.uniform(0.3, 1.5)
        amplitude3 = np.random.uniform(0.2, 1.0)
        
        freq1 = np.random.uniform(0.02, 0.05)
        freq2 = np.random.uniform(0.1, 0.2)
        freq3 = np.random.uniform(0.3, 0.5)
        
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        phase3 = np.random.uniform(0, 2*np.pi)
        
        # Tendance long-terme
        trend = np.random.uniform(-0.01, 0.01)
        
        # Génération de la série complète
        t = np.arange(seq_len + forecast_horizon)
        series = (amplitude1 * np.sin(2*np.pi*freq1*t + phase1) +
                 amplitude2 * np.sin(2*np.pi*freq2*t + phase2) +
                 amplitude3 * np.sin(2*np.pi*freq3*t + phase3) +
                 trend * t)
        
        # Ajout de bruit
        series += np.random.normal(0, 0.1, size=len(series))
        
        # Séparation entrée/sortie
        X.append(series[:seq_len].reshape(-1, n_features))
        y.append(series[seq_len:seq_len+forecast_horizon].reshape(-1, n_features))
    
    return np.array(X), np.array(y)


# =============================================================================
# Couche d'Attention Cross-Attention (Bahdanau-style)
# =============================================================================

class BahdanauAttention(layers.Layer):
    """
    Implémentation de l'attention Bahdanau pour Seq2Seq.
    Permet au décodeur de "regarder" les états de l'encodeur.
    """
    def __init__(self, units, **kwargs):
        super(BahdanauAttention, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        # W1 pour les états de l'encodeur
        self.W1 = self.add_weight(
            name="W1",
            shape=(input_shape[0][-1], self.units),
            initializer="glorot_uniform",
            trainable=True
        )
        
        # W2 pour l'état du décodeur
        self.W2 = self.add_weight(
            name="W2",
            shape=(input_shape[1][-1], self.units),
            initializer="glorot_uniform",
            trainable=True
        )
        
        # V pour le score final
        self.V = self.add_weight(
            name="V",
            shape=(self.units, 1),
            initializer="glorot_uniform",
            trainable=True
        )
        
        super(BahdanauAttention, self).build(input_shape)
    
    def call(self, inputs):
        """
        Args:
            inputs: [encoder_outputs, decoder_state]
                encoder_outputs: (batch, seq_len, encoder_dim)
                decoder_state: (batch, decoder_dim)
        
        Returns:
            context_vector: (batch, encoder_dim)
            attention_weights: (batch, seq_len)
        """
        encoder_outputs, decoder_state = inputs
        
        # Expansion du decoder_state pour le broadcasting
        # (batch, decoder_dim) -> (batch, 1, decoder_dim)
        decoder_state_expanded = tf.expand_dims(decoder_state, 1)
        
        # Calcul du score: score = V * tanh(W1*encoder + W2*decoder)
        # (batch, seq_len, units)
        score = tf.nn.tanh(
            tf.matmul(encoder_outputs, self.W1) + 
            tf.matmul(decoder_state_expanded, self.W2)
        )
        
        # (batch, seq_len, 1)
        attention_scores = tf.matmul(score, self.V)
        
        # (batch, seq_len)
        attention_scores = tf.squeeze(attention_scores, axis=-1)
        
        # Softmax pour obtenir les poids
        attention_weights = tf.nn.softmax(attention_scores, axis=1)
        
        # (batch, seq_len, 1)
        attention_weights_expanded = tf.expand_dims(attention_weights, -1)
        
        # Context vector: somme pondérée des encoder outputs
        # (batch, encoder_dim)
        context_vector = tf.reduce_sum(
            attention_weights_expanded * encoder_outputs, 
            axis=1
        )
        
        return context_vector, attention_weights


# =============================================================================
# Modèle Seq2Seq avec Bi-LSTM Encoder et Attention Decoder
# =============================================================================

class Seq2SeqAttentionModel(keras.Model):
    """
    Modèle Sequence-to-Sequence avec:
    - Encodeur: Bi-directional LSTM
    - Décodeur: LSTM avec mécanisme d'attention cross-attention
    """
    def __init__(self, encoder_units, decoder_units, attention_units, 
                 output_dim, forecast_horizon, **kwargs):
        super(Seq2SeqAttentionModel, self).__init__(**kwargs)
        
        self.encoder_units = encoder_units
        self.decoder_units = decoder_units
        self.forecast_horizon = forecast_horizon
        self.output_dim = output_dim
        
        # Encodeur Bi-directional LSTM
        self.encoder = layers.Bidirectional(
            layers.LSTM(encoder_units, return_sequences=True, return_state=True),
            name="bidirectional_encoder"
        )
        
        # Attention
        self.attention = BahdanauAttention(attention_units, name="bahdanau_attention")
        
        # Décodeur LSTM
        self.decoder_lstm = layers.LSTM(
            decoder_units, 
            return_sequences=False, 
            return_state=True,
            name="decoder_lstm"
        )
        
        # Couche de sortie
        self.output_layer = layers.Dense(output_dim, name="output_dense")
        
        # Pour stocker les poids d'attention
        self.attention_weights_history = []
    
    def call(self, inputs, training=False):
        """
        Args:
            inputs: (batch, seq_len, input_dim)
        
        Returns:
            outputs: (batch, forecast_horizon, output_dim)
        """
        # Phase d'encodage
        encoder_outputs, forward_h, forward_c, backward_h, backward_c = self.encoder(inputs)
        
        # Combiner les états forward et backward pour initialiser le décodeur
        decoder_state_h = layers.Concatenate()([forward_h, backward_h])
        decoder_state_c = layers.Concatenate()([forward_c, backward_c])
        
        # Adapter la dimension si nécessaire
        if decoder_state_h.shape[-1] != self.decoder_units:
            adapter = layers.Dense(self.decoder_units)
            decoder_state_h = adapter(decoder_state_h)
            decoder_state_c = adapter(decoder_state_c)
        
        # Phase de décodage avec attention
        outputs = []
        self.attention_weights_history = []
        
        # Initialisation de l'entrée du décodeur
        decoder_input = tf.zeros((tf.shape(inputs)[0], self.output_dim))
        
        for t in range(self.forecast_horizon):
            # Attention sur les sorties de l'encodeur
            context_vector, attention_weights = self.attention(
                [encoder_outputs, decoder_state_h]
            )
            
            if training:
                self.attention_weights_history.append(attention_weights)
            
            # Concaténer le context vector avec l'entrée du décodeur
            decoder_input_combined = layers.Concatenate()(
                [tf.expand_dims(decoder_input, 1), 
                 tf.expand_dims(context_vector, 1)]
            )
            
            # Passer par le LSTM du décodeur
            decoder_output, decoder_state_h, decoder_state_c = self.decoder_lstm(
                decoder_input_combined,
                initial_state=[decoder_state_h, decoder_state_c]
            )
            
            # Prédiction
            output = self.output_layer(decoder_output)
            outputs.append(output)
            
            # La sortie devient l'entrée du prochain pas (teacher forcing désactivé en inférence)
            decoder_input = output
        
        # Stack des sorties
        outputs = tf.stack(outputs, axis=1)
        
        return outputs


def build_seq2seq_model(input_dim, encoder_units=128, decoder_units=256, 
                        attention_units=64, forecast_horizon=20):
    """
    Construit et compile le modèle Seq2Seq avec attention.
    """
    model = Seq2SeqAttentionModel(
        encoder_units=encoder_units,
        decoder_units=decoder_units,
        attention_units=attention_units,
        output_dim=input_dim,
        forecast_horizon=forecast_horizon
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model


# =============================================================================
# Calcul de l'Attention Span (MLOps avec MLflow)
# =============================================================================

def calculate_attention_span(attention_weights, threshold=0.01):
    """
    Calcule l'"Attention Span" - la distance maximale vers le passé
    où les poids d'attention sont significativement non-nuls.
    
    Args:
        attention_weights: Tensor de forme (batch, seq_len) ou liste de tensors
        threshold: Seuil pour considérer un poids comme significatif
    
    Returns:
        mean_span: Span moyen sur le batch
        max_span: Span maximum observé
    """
    if isinstance(attention_weights, list):
        # Moyenne sur tous les pas de temps
        attention_weights = tf.reduce_mean(tf.stack(attention_weights), axis=0)
    
    attention_weights = attention_weights.numpy()
    spans = []
    
    for weights in attention_weights:
        # Trouver les positions avec poids > threshold
        significant_positions = np.where(weights > threshold)[0]
        
        if len(significant_positions) > 0:
            # Span = différence entre première et dernière position significative
            span = significant_positions[-1] - significant_positions[0] + 1
            spans.append(span)
        else:
            spans.append(0)
    
    return np.mean(spans), np.max(spans)


# =============================================================================
# Entraînement avec MLflow Tracking
# =============================================================================

def train_with_mlflow(model, X_train, y_train, X_val, y_val, 
                      seq_len, epochs=50, batch_size=32):
    """
    Entraîne le modèle avec suivi MLflow.
    """
    # Initialisation de MLflow
    mlflow.set_experiment("Seq2Seq_LSTM_Attention")
    
    with mlflow.start_run(run_name=f"seq2seq_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log des hyperparamètres
        mlflow.log_param("encoder_units", model.encoder_units)
        mlflow.log_param("decoder_units", model.decoder_units)
        mlflow.log_param("sequence_length", seq_len)
        mlflow.log_param("forecast_horizon", model.forecast_horizon)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("epochs", epochs)
        
        # Callback personnalisé pour tracker l'attention span
        class AttentionSpanCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                # Prédiction sur un batch de validation
                sample_batch = X_val[:32]
                _ = model(sample_batch, training=True)
                
                if model.attention_weights_history:
                    mean_span, max_span = calculate_attention_span(
                        model.attention_weights_history
                    )
                    
                    # Log dans MLflow
                    mlflow.log_metric("attention_span_mean", mean_span, step=epoch)
                    mlflow.log_metric("attention_span_max", max_span, step=epoch)
                    
                    print(f"\nAttention Span - Mean: {mean_span:.2f}, Max: {max_span:.2f}")
        
        # Callbacks
        callbacks = [
            AttentionSpanCallback(),
            keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=10, 
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=5
            )
        ]
        
        # Entraînement
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Log des métriques finales
        mlflow.log_metric("final_train_loss", history.history['loss'][-1])
        mlflow.log_metric("final_val_loss", history.history['val_loss'][-1])
        
        # Sauvegarde du modèle
        mlflow.tensorflow.log_model(model, "model")
        
        print("\n✓ Entraînement terminé et loggé dans MLflow")
        
    return history


# =============================================================================
# Script principal
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("PARTIE 2: SEQ2SEQ LSTM-ATTENTION AVEC MLFLOW")
    print("=" * 70)
    
    # Paramètres
    N_SAMPLES = 2000
    SEQ_LEN = 100
    FORECAST_HORIZON = 20
    N_FEATURES = 1
    
    # Génération des données
    print("\n1. Génération des données synthétiques...")
    X, y = generate_synthetic_timeseries(
        n_samples=N_SAMPLES,
        seq_len=SEQ_LEN,
        forecast_horizon=FORECAST_HORIZON,
        n_features=N_FEATURES
    )
    
    print(f"   Forme X: {X.shape}, Forme y: {y.shape}")
    
    # Split train/validation
    split_idx = int(0.8 * N_SAMPLES)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Construction du modèle
    print("\n2. Construction du modèle Seq2Seq avec attention...")
    model = build_seq2seq_model(
        input_dim=N_FEATURES,
        encoder_units=64,
        decoder_units=128,
        attention_units=32,
        forecast_horizon=FORECAST_HORIZON
    )
    
    # Build du modèle
    model.build(input_shape=(None, SEQ_LEN, N_FEATURES))
    print(f"   Nombre de paramètres: {model.count_params():,}")
    
    # Entraînement avec MLflow
    print("\n3. Entraînement avec MLflow tracking...")
    history = train_with_mlflow(
        model, X_train, y_train, X_val, y_val,
        seq_len=SEQ_LEN,
        epochs=30,
        batch_size=32
    )
    
    # Visualisation des résultats
    print("\n4. Visualisation des résultats...")
    
    # Prédictions sur quelques exemples
    sample_indices = np.random.choice(len(X_val), 3, replace=False)
    X_samples = X_val[sample_indices]
    y_true = y_val[sample_indices]
    y_pred = model.predict(X_samples, verbose=0)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    for i, ax in enumerate(axes):
        # Tracer l'historique
        ax.plot(range(SEQ_LEN), X_samples[i, :, 0], 
                label='Historique', color='blue', linewidth=2)
        
        # Tracer la vérité terrain
        ax.plot(range(SEQ_LEN, SEQ_LEN + FORECAST_HORIZON), y_true[i, :, 0],
                label='Vérité terrain', color='green', linewidth=2)
        
        # Tracer la prédiction
        ax.plot(range(SEQ_LEN, SEQ_LEN + FORECAST_HORIZON), y_pred[i, :, 0],
                label='Prédiction', color='red', linestyle='--', linewidth=2)
        
        ax.axvline(x=SEQ_LEN, color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel('Temps')
        ax.set_ylabel('Valeur')
        ax.set_title(f'Échantillon {i+1} - Prédiction vs Vérité Terrain')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('seq2seq_predictions.png', dpi=150, bbox_inches='tight')
    print("   Visualisation sauvegardée: 'seq2seq_predictions.png'")
    
    print("\n" + "=" * 70)
    print("✓ Partie 2 terminée avec succès!")
    print("=" * 70)