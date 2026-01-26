import tensorflow as tf
from tensorflow import keras
import numpy as np

# 1.2: PREPARING THE CIFAR-10 DATA
# 1. Load the CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# 2. Normalize pixel values to [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 3. Convert labels to One-Hot Encoding format
NUM_CLASSES = 10
y_train = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
y_test = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)

INPUT_SHAPE = x_train.shape[1:]  # (32, 32, 3)

print(f"Input data shape: {INPUT_SHAPE}")
# TODO: Print the shape of the labels after conversion
print(f"Training labels shape after conversion: {y_train.shape}")
print(f"Test labels shape after conversion: {y_test.shape}")


# 2.1: EXERCISE 1: CLASSIC CNN ARCHITECTURE

def build_basic_cnn(input_shape, num_classes):
    model = keras.Sequential([
        # Convolutional Layer 1: 32 filters, 3x3 size, ReLU activation
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                           input_shape=input_shape),

        # Pooling Layer 1: Max Pooling 2x2
        # TODO: Add the Max Pooling layer
        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Convolutional Layer 2: 64 filters, 3x3 size, ReLU activation
        # TODO: Add the second Conv2D layer
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),

        # Pooling Layer 2: Max Pooling 2x2
        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Flatten Layer to transition to Dense layers
        keras.layers.Flatten(),

        # Dense Layer 1: 512 units, ReLU activation
        keras.layers.Dense(512, activation='relu'),

        # Output Layer: num_classes units, Softmax activation
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Build and compile the model
model_cnn = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
model_cnn.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

# Display the model's architecture
model_cnn.summary()

# Train the model
print("\n--- Training the Classic CNN ---")
history = model_cnn.fit(
    x_train, y_train,
    batch_size=64,
    epochs=10,  # At least 10 epochs
    validation_split=0.1  # 10% of training data for validation
)

# TODO: Evaluate the model on x_test, y_test and display the accuracy.
print("\n--- Evaluating the Classic CNN ---")
loss, accuracy = model_cnn.evaluate(x_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")


# 2.2: EXERCISE 2: INTRODUCTION TO RESIDUAL BLOCKS (RESNETS)

# 1. Analyze the role of the simplified residual_block function below.
# 2. Question: Explain the advantage of adding the input x to the output of the convolutional path.
# Answer provided in Part 1, Section 4. The main advantage is to fight the vanishing gradient problem in deep networks,
# allowing gradients to flow more easily through the skip connection. This enables the training of much deeper models.

def residual_block(x, filters, kernel_size=(3, 3), stride=1):
    shortcut = x  # sauvegarde du skip connection

    # Main path
    y = keras.layers.Conv2D(filters, kernel_size,
                            strides=stride,
                            padding='same',
                            activation='relu')(x)
    y = keras.layers.Conv2D(filters, kernel_size,
                            padding='same')(y)

    # Projection du skip connection si nécessaire
    if stride != 1 or x.shape[-1] != filters:
        shortcut = keras.layers.Conv2D(filters, (1, 1),
                                       strides=stride,
                                       padding='same')(shortcut)

    # Addition
    z = keras.layers.Add()([shortcut, y])
    z = keras.layers.Activation('relu')(z)

    return z


# TODO: Build a small architecture using 3 consecutive residual blocks
def build_resnet(input_shape, num_classes):
    input_layer = keras.Input(shape=input_shape)
    
    # First block
    x = residual_block(input_layer, 32)
    # Second block with stride=2 to reduce dimensions
    x = residual_block(x, 64, stride=2)
    # Third block
    x = residual_block(x, 64)

    # Global Average Pooling to flatten the output before the final dense layer
    x = keras.layers.GlobalAveragePooling2D()(x)
    
    # Output layer
    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=input_layer, outputs=outputs)
    return model

# Build and compile the ResNet model
model_resnet = build_resnet(INPUT_SHAPE, NUM_CLASSES)
model_resnet.compile(optimizer='adam',
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])

# Display the model's architecture
model_resnet.summary()

# Train the ResNet model
print("\n--- Training the ResNet ---")
history_resnet = model_resnet.fit(
    x_train, y_train,
    batch_size=64,
    epochs=10,
    validation_split=0.1
)

# Evaluate the ResNet model
print("\n--- Evaluating the ResNet ---")
loss_resnet, accuracy_resnet = model_resnet.evaluate(x_test, y_test)
print(f"ResNet Test Accuracy: {accuracy_resnet * 100:.2f}%")