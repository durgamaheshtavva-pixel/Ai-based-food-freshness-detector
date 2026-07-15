"""
Food Freshness Detection - Complete Training Pipeline
Includes: Data Preprocessing, Augmentation, Model Training, and Evaluation
"""

import os
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 50
DATASET_PATH = "Dataset"
MODEL_SAVE_PATH = "app"

CLASS_NAMES = ['Very Fresh', 'Fresh', 'Slightly Aged', 'Stale', 'Spoiled']
NUM_CLASSES = len(CLASS_NAMES)

# ============================================================================
# DATA PREPROCESSING & AUGMENTATION
# ============================================================================

def preprocess_image(image_path):
    """Apply preprocessing: resize, normalize, Gaussian blur."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_HEIGHT, IMG_WIDTH))
    img_blurred = cv2.GaussianBlur(img, (5, 5), 0)
    img_normalized = img_blurred / 255.0
    return img_normalized

def augment_image(image):
    """Data augmentation: flip, rotation (±15°, 180°), brightness."""
    augmented = [image, np.fliplr(image)]
    rows, cols = image.shape[:2]
    
    for angle in [15, -15]:
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        augmented.append(cv2.warpAffine(image, M, (cols, rows)))
    
    augmented.append(np.clip(image * 1.2, 0, 1))
    augmented.append(np.rot90(image, 2))
    
    return augmented

# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

def create_alexnet_model():
    """AlexNet: 5 Conv layers + 3 FC layers + ReLU + Dropout"""
    model = Sequential([
        Conv2D(96, (11, 11), strides=4, activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        MaxPooling2D((3, 3), strides=2),
        Conv2D(256, (5, 5), padding='same', activation='relu'),
        MaxPooling2D((3, 3), strides=2),
        Conv2D(384, (3, 3), padding='same', activation='relu'),
        Conv2D(384, (3, 3), padding='same', activation='relu'),
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        MaxPooling2D((3, 3), strides=2),
        Flatten(),
        Dense(4096, activation='relu'),
        Dropout(0.5),
        Dense(4096, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def create_mobilenetv2_model():
    """MobileNetV2: Transfer learning with ImageNet weights"""
    base_model = MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                             include_top=False, weights='imagenet')
    base_model.trainable = False
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_data_generators():
    """Prepare data generators with augmentation."""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        zoom_range=0.1,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH, target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE, class_mode='categorical', subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        DATASET_PATH, target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE, class_mode='categorical', subset='validation'
    )
    
    return train_generator, validation_generator

# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(model, model_name, train_gen, val_gen):
    """Train model with checkpointing and early stopping."""
    checkpoint = ModelCheckpoint(
        f'{MODEL_SAVE_PATH}/{model_name}_best_model.keras',
        monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
    )
    
    history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS,
                       callbacks=[checkpoint, early_stop], verbose=1)
    
    model.save(f'{MODEL_SAVE_PATH}/{model_name}_model.keras')
    return history

def plot_training_history(history, model_name):
    """Plot and save training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Val')
    ax1.set_title(f'{model_name} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Val')
    ax2.set_title(f'{model_name} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_training_history.png')
    plt.close()

# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(model_name):
    """Evaluate model and generate metrics."""
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}")
    
    model = load_model(f"{MODEL_SAVE_PATH}/{model_name}_best_model.keras")
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        DATASET_PATH, target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )
    
    loss, accuracy = model.evaluate(test_gen, verbose=1)
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes
    
    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrix.png')
    plt.close()
    
    print(f"\nAccuracy: {accuracy:.4f}, Loss: {loss:.4f}")
    return accuracy, loss

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Complete training pipeline."""
    print("="*60)
    print("Food Freshness Detection - Training Pipeline")
    print("="*60)
    
    # Prepare data
    print("\n[1/5] Preparing data...")
    train_gen, val_gen = prepare_data_generators()
    print(f"✓ Train: {train_gen.samples}, Val: {val_gen.samples}")
    
    # Train AlexNet
    print("\n[2/5] Training AlexNet...")
    alexnet = create_alexnet_model()
    print(f"✓ Parameters: {alexnet.count_params():,}")
    alexnet_history = train_model(alexnet, "AlexNet", train_gen, val_gen)
    plot_training_history(alexnet_history, "AlexNet")
    
    # Train MobileNetV2
    print("\n[3/5] Training MobileNetV2...")
    mobilenet = create_mobilenetv2_model()
    print(f"✓ Parameters: {mobilenet.count_params():,}")
    mobilenet_history = train_model(mobilenet, "MobileNetV2", train_gen, val_gen)
    plot_training_history(mobilenet_history, "MobileNetV2")
    
    # Evaluate models
    print("\n[4/5] Evaluating models...")
    alexnet_acc, _ = evaluate_model("AlexNet")
    mobilenet_acc, _ = evaluate_model("MobileNetV2")
    
    # Summary
    print("\n[5/5] Training Complete!")
    print("="*60)
    print(f"AlexNet Accuracy: {alexnet_acc:.4f}")
    print(f"MobileNetV2 Accuracy: {mobilenet_acc:.4f}")
    print(f"Best Model: {'AlexNet' if alexnet_acc > mobilenet_acc else 'MobileNetV2'}")
    print(f"Models saved to: {MODEL_SAVE_PATH}/")
    print("="*60)

if __name__ == "__main__":
    main()
