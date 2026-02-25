# Fake Image Detection — Full Pipeline
# ============================================================
# STEP 1: Install dependencies in terminal:
#   pip install tensorflow pillow scikit-learn matplotlib seaborn pandas numpy
#
# STEP 2: Run this file:
#   python fake_image_detection.py
#
# STEP 3: After training, test your own photo:
#   Change the path at the very bottom of this file
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import itertools

from PIL import Image, ImageChops, ImageEnhance
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

sns.set(style='white', context='notebook', palette='deep')
np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE   = 128
QUALITY    = 90
EPOCHS     = 30
BATCH_SIZE = 16

# ============================================================
# YOUR DATASET PATHS (already set correctly for your PC)
# ============================================================
BASE = r"C:\Users\gabri\.cache\kagglehub\datasets\shivamardeshna\real-and-fake-images-dataset-for-image-forensics\versions\1"

TRAIN_REAL = os.path.join(BASE, "Data Set 1", "Data Set 1", "train",      "real")
TRAIN_FAKE = os.path.join(BASE, "Data Set 1", "Data Set 1", "train",      "fake")
VAL_REAL   = os.path.join(BASE, "Data Set 1", "Data Set 1", "validation", "real")
VAL_FAKE   = os.path.join(BASE, "Data Set 1", "Data Set 1", "validation", "fake")
TEST_REAL  = os.path.join(BASE, "Data Set 1", "Data Set 1", "test",       "real")
TEST_FAKE  = os.path.join(BASE, "Data Set 1", "Data Set 1", "test",       "fake")

print("\n Checking dataset folders...")
all_ok = True
for name, path in [
    ("Train Real", TRAIN_REAL),
    ("Train Fake", TRAIN_FAKE),
    ("Val Real",   VAL_REAL),
    ("Val Fake",   VAL_FAKE),
    ("Test Real",  TEST_REAL),
    ("Test Fake",  TEST_FAKE),
]:
    exists = os.path.exists(path)
    status = "OK" if exists else "NOT FOUND"
    print(f"  [{status}] {name}: {path}")
    if not exists:
        all_ok = False

if not all_ok:
    print("\n Some folders not found. Please check your BASE path above.")
else:
    print("\n All folders found! Starting...\n")


# ============================================================
# ELA FUNCTION
# ============================================================
def convert_to_ela_image(path, quality=90):
    """Convert image to Error Level Analysis format."""
    resaved_path = path + ".resaved.jpg"
    try:
        im = Image.open(path).convert('RGB')
        im.save(resaved_path, 'JPEG', quality=quality)
        resaved_im = Image.open(resaved_path)

        ela_im   = ImageChops.difference(im, resaved_im)
        extrema  = ela_im.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        if max_diff == 0:
            max_diff = 1

        scale  = 255.0 / max_diff
        ela_im = ImageEnhance.Brightness(ela_im).enhance(scale)
        return ela_im

    finally:
        if os.path.exists(resaved_path):
            os.remove(resaved_path)


# ============================================================
# LOAD IMAGES
# ============================================================
def load_from_folders(real_dir, fake_dir, limit=None):
    """Load image paths from real and fake folders."""
    extensions = ('.jpg', '.jpeg', '.png')

    real_files = [f for f in os.listdir(real_dir) if f.lower().endswith(extensions)]
    fake_files = [f for f in os.listdir(fake_dir) if f.lower().endswith(extensions)]

    if limit:
        real_files = real_files[:limit]
        fake_files = fake_files[:limit]

    pairs = []
    for fname in real_files:
        pairs.append((os.path.join(real_dir, fname), 0))  # 0 = real

    for fname in fake_files:
        pairs.append((os.path.join(fake_dir, fname), 1))  # 1 = fake

    print(f"  {len(real_files)} real + {len(fake_files)} fake = {len(pairs)} total images")
    return pairs


def prepare_dataset(pairs):
    """Convert all images to ELA arrays."""
    X, Y  = [], []
    total = len(pairs)

    for i, (path, label) in enumerate(pairs):
        try:
            ela_img = convert_to_ela_image(path, QUALITY).resize((IMG_SIZE, IMG_SIZE))
            x = np.array(ela_img) / 255.0
            if x.shape == (IMG_SIZE, IMG_SIZE, 3):
                X.append(x)
                Y.append(label)
        except Exception as e:
            print(f"\n  Skipping {os.path.basename(path)}: {e}")

        # Progress bar
        done = int(30 * (i + 1) / total)
        print(f"\r  [{('=' * done):{30}}] {i+1}/{total}", end='', flush=True)

    print()
    return np.array(X), np.array(Y)


# ============================================================
# BUILD MODEL
# ============================================================
def build_model():
    """Build MobileNetV2 transfer learning model."""
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ============================================================
# TRAIN MODEL
# ============================================================
def train_model(model, X_train, Y_train, X_val, Y_val):
    """Train with augmentation and early stopping."""
    datagen = ImageDataGenerator(
        rotation_range=15,
        zoom_range=0.15,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1
    )
    datagen.fit(X_train)

    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history = model.fit(
        datagen.flow(X_train, Y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, Y_val),
        callbacks=callbacks,
        verbose=2
    )
    return history


# ============================================================
# PLOTS
# ============================================================
def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['loss'],     label='Train Loss',      linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['accuracy'],     label='Train Accuracy',      linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print("  Saved: training_history.png")


def plot_confusion_matrix(cm):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix', fontsize=14)
    plt.colorbar()

    classes    = ['Real', 'Fake']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, f'{cm[i,j]}',
                 horizontalalignment='center',
                 color='white' if cm[i, j] > thresh else 'black',
                 fontsize=14)

    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    print("  Saved: confusion_matrix.png")


def show_ela_samples(n=3):
    """Show original vs ELA for real and fake images."""
    real_imgs = [f for f in os.listdir(TRAIN_REAL)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:n]
    fake_imgs = [f for f in os.listdir(TRAIN_FAKE)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:n]

    fig, axes = plt.subplots(4, n, figsize=(5 * n, 16))

    for i, fname in enumerate(real_imgs):
        path = os.path.join(TRAIN_REAL, fname)
        axes[0][i].imshow(Image.open(path).convert('RGB'))
        axes[0][i].set_title('Real Original', fontsize=10)
        axes[0][i].axis('off')
        axes[1][i].imshow(convert_to_ela_image(path))
        axes[1][i].set_title('Real ELA', fontsize=10)
        axes[1][i].axis('off')

    for i, fname in enumerate(fake_imgs):
        path = os.path.join(TRAIN_FAKE, fname)
        axes[2][i].imshow(Image.open(path).convert('RGB'))
        axes[2][i].set_title('Fake Original', fontsize=10)
        axes[2][i].axis('off')
        axes[3][i].imshow(convert_to_ela_image(path))
        axes[3][i].set_title('Fake ELA', fontsize=10)
        axes[3][i].axis('off')

    plt.suptitle('ELA Analysis — Real vs Fake', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig('ela_samples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: ela_samples.png")


# ============================================================
# PREDICT ANY IMAGE
# ============================================================
def predict_image(img_path, model, show_ela=True):
 
    if not os.path.exists(img_path):
        print(f"  File not found: {img_path}")
        return None, None, None

    try:
        ela = convert_to_ela_image(img_path, QUALITY).resize((IMG_SIZE, IMG_SIZE))
        x   = np.array(ela) / 255.0
        x   = x.reshape(1, IMG_SIZE, IMG_SIZE, 3)

        pred      = model.predict(x, verbose=0)
        conf_real = float(pred[0][0])
        conf_fake = float(pred[0][1])

        # Decide verdict
        if conf_fake >= 0.75:
            verdict       = "FAKE / TAMPERED"
            verdict_color = 'red'
            emoji         = "[FAKE]"
        elif conf_real >= 0.75:
            verdict       = "REAL"
            verdict_color = 'green'
            emoji         = "[REAL]"
        else:
            verdict       = "UNCERTAIN"
            verdict_color = 'orange'
            emoji         = "[UNCERTAIN]"

        # Show image + ELA side by side
        if show_ela:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            axes[0].imshow(Image.open(img_path).convert('RGB'))
            axes[0].set_title('Original Image', fontsize=12)
            axes[0].axis('off')

            axes[1].imshow(ela)
            axes[1].set_title('ELA Analysis', fontsize=12)
            axes[1].axis('off')

            fig.suptitle(
                f"{emoji} Verdict: {verdict}  |  Real: {conf_real:.1%}  |  Fake: {conf_fake:.1%}",
                fontsize=13,
                color=verdict_color,
                fontweight='bold'
            )
            plt.tight_layout()
            plt.savefig('prediction_result.png', dpi=150, bbox_inches='tight')
            plt.show()

        # Print result in terminal
        print("\n" + "=" * 45)
        print(f"  Image   : {os.path.basename(img_path)}")
        print(f"  Real    : {conf_real:.1%}")
        print(f"  Fake    : {conf_fake:.1%}")
        print(f"  Verdict : {verdict}")
        print("=" * 45)

        return verdict, conf_real, conf_fake

    except Exception as e:
        print(f"  Error: {e}")
        return None, None, None


def predict_multiple(image_paths, model):
    """Check multiple images at once and print a summary."""
    results = []
    for path in image_paths:
        verdict, conf_real, conf_fake = predict_image(path, model, show_ela=False)
        results.append({
            'Image'  : os.path.basename(path),
            'Real %' : f"{conf_real:.1%}" if conf_real is not None else "Error",
            'Fake %' : f"{conf_fake:.1%}" if conf_fake is not None else "Error",
            'Verdict': verdict or "Error"
        })

    df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("  PREDICTION SUMMARY")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60)
    return df


# ============================================================
# MAIN — runs automatically when you execute this file
# ============================================================
def main():
    print("=" * 60)
    print("  Fake Image Detection — ELA + MobileNetV2")
    print("=" * 60)

    # Show ELA comparison samples
    print("\nStep 1: Generating ELA sample images...")
    show_ela_samples(n=3)

    # Load images
    # limit=500 means 500 real + 500 fake images
    # Lower to 200 if your PC runs out of memory
    # Raise to 1000 if your PC has 16GB+ RAM
    print("\nStep 2: Loading training images...")
    train_pairs = load_from_folders(TRAIN_REAL, TRAIN_FAKE, limit=500)

    print("\nStep 3: Loading validation images...")
    val_pairs = load_from_folders(VAL_REAL, VAL_FAKE, limit=100)

    # Convert to ELA
    print("\nStep 4: Converting training images to ELA...")
    print("  (This takes a few minutes, please wait...)")
    X_train, Y_train = prepare_dataset(train_pairs)

    print("\nStep 5: Converting validation images to ELA...")
    X_val, Y_val = prepare_dataset(val_pairs)

    print(f"\n  Training   : {X_train.shape[0]} images")
    print(f"  Validation : {X_val.shape[0]} images")

    # One-hot encode
    Y_train_cat = to_categorical(Y_train, 2)
    Y_val_cat   = to_categorical(Y_val,   2)

    # Build model
    print("\nStep 6: Building model...")
    model = build_model()
    model.summary()

    # Train
    print("\nStep 7: Training model (this takes 10-30 minutes)...")
    history = train_model(model, X_train, Y_train_cat, X_val, Y_val_cat)

    # Evaluate
    print("\nStep 8: Evaluating model...")
    val_loss, val_acc = model.evaluate(X_val, Y_val_cat, verbose=0)
    print(f"\n  Validation Accuracy : {val_acc:.2%}")
    print(f"  Validation Loss     : {val_loss:.4f}")

    Y_pred         = model.predict(X_val, verbose=0)
    Y_pred_classes = np.argmax(Y_pred, axis=1)

    print("\n  Classification Report:")
    print(classification_report(Y_val, Y_pred_classes,
                                target_names=['Real', 'Fake'],
                                zero_division=0))

    # Plots
    print("\nStep 9: Saving plots...")
    plot_training_history(history)
    cm = confusion_matrix(Y_val, Y_pred_classes)
    plot_confusion_matrix(cm)

    # Test set evaluation
    print("\nStep 10: Testing on test set...")
    test_pairs = load_from_folders(TEST_REAL, TEST_FAKE, limit=100)
    X_test, Y_test = prepare_dataset(test_pairs)
    Y_test_cat = to_categorical(Y_test, 2)
    test_loss, test_acc = model.evaluate(X_test, Y_test_cat, verbose=0)
    print(f"\n  Test Accuracy : {test_acc:.2%}")
    print(f"  Test Loss     : {test_loss:.4f}")

    # Save model
    model.save("ela_cnn_model.h5")
    print("\n  Model saved to: ela_cnn_model.h5")
    print("\n TRAINING COMPLETE!")

    return model


# ============================================================
# START HERE
# ============================================================
if __name__ == "__main__":

    # Train the model
    model = main()

    # ── Auto-test on dataset images ───────────────────────────
    print("\nAuto-testing on sample images from dataset...")
    real_samples = [
        os.path.join(TEST_REAL, f)
        for f in os.listdir(TEST_REAL)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ][:3]

    fake_samples = [
        os.path.join(TEST_FAKE, f)
        for f in os.listdir(TEST_FAKE)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ][:3]

    predict_multiple(real_samples + fake_samples, model)

    # ===========================================================
    # TEST YOUR OWN PHOTO
    # ===========================================================
    # Remove the # from the line below and change the path:
    #
    # predict_image(r"C:\Users\gabri\Pictures\yourphoto.jpg", model)
    #
    # To test multiple photos at once:
    #
    # predict_multiple([
    #     r"C:\Users\gabri\Pictures\photo1.jpg",
    #     r"C:\Users\gabri\Desktop\photo2.jpg",
    #     r"C:\Users\gabri\Downloads\photo3.jpg",
    # ], model)
    # ===========================================================


# ===========================================================
# PREDICT LATER WITHOUT RETRAINING
# ===========================================================
# If you already trained and saved the model, just run this:
#
# from tensorflow.keras.models import load_model
# model = load_model("ela_cnn_model.h5")
# predict_image(r"C:\Users\gabri\Pictures\yourphoto.jpg", model)
# ===========================================================
