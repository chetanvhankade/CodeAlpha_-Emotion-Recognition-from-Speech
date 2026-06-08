# ============================================================
# EMOTION RECOGNITION FROM SPEECH USING CNN + MFCC
# Dataset: RAVDESS
# ============================================================

import os
import numpy as np
import pandas as pd
import librosa
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping

# ============================================================
# DATASET LOCATION
# ============================================================

DATASET_PATH = "RAVDESS"

# ============================================================
# EMOTION MAPPING FOR RAVDESS
# ============================================================

emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(file_path):

    try:

        signal, sr = librosa.load(
            file_path,
            duration=3,
            offset=0.5
        )

        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=sr,
            n_mfcc=40
        )

        mfcc = np.mean(
            mfcc.T,
            axis=0
        )

        return mfcc

    except Exception as e:

        print("Error:", file_path)
        return None


# ============================================================
# LOAD DATASET
# ============================================================

features = []
labels = []

print("Loading Audio Files...")

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".wav"):

            path = os.path.join(root, file)

            parts = file.split("-")

            emotion_code = parts[2]

            emotion = emotion_dict.get(
                emotion_code
            )

            feature = extract_features(path)

            if feature is not None:

                features.append(feature)

                labels.append(emotion)

print("\nDataset Loaded Successfully")
print("Total Samples:", len(features))

# ============================================================
# CONVERT TO NUMPY
# ============================================================

X = np.array(features)
y = np.array(labels)

print("Feature Shape:", X.shape)

# ============================================================
# LABEL ENCODING
# ============================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

joblib.dump(
    encoder,
    "label_encoder.pkl"
)

print("\nEmotion Classes")

for i, emotion in enumerate(
        encoder.classes_
):

    print(i, ":", emotion)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================================================
# RESHAPE FOR CNN
# ============================================================

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape :", X_test.shape)

# ============================================================
# BUILD CNN MODEL
# ============================================================

model = Sequential()

model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation='relu',
        input_shape=(40, 1)
    )
)

model.add(BatchNormalization())

model.add(MaxPooling1D(2))

model.add(
    Conv1D(
        filters=128,
        kernel_size=3,
        activation='relu'
    )
)

model.add(BatchNormalization())

model.add(MaxPooling1D(2))

model.add(Flatten())

model.add(Dense(
    256,
    activation='relu'
))

model.add(Dropout(0.3))

model.add(Dense(
    128,
    activation='relu'
))

model.add(Dropout(0.3))

model.add(Dense(
    len(np.unique(y)),
    activation='softmax'
))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary")
model.summary()

# ============================================================
# TRAIN MODEL
# ============================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop]
)

# ============================================================
# EVALUATION
# ============================================================

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Accuracy:",
      round(accuracy * 100, 2),
      "%")

# ============================================================
# PREDICTIONS
# ============================================================

y_pred_prob = model.predict(
    X_test
)

y_pred = np.argmax(
    y_pred_prob,
    axis=1
)

print("\nClassification Report")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=
        encoder.classes_
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=
    encoder.classes_,
    yticklabels=
    encoder.classes_
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

# ============================================================
# TRAINING CURVES
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.legend()

plt.title("Accuracy Curve")

plt.show()

# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    "emotion_recognition_model.h5"
)

print("\nModel Saved Successfully")

# ============================================================
# SINGLE AUDIO PREDICTION FUNCTION
# ============================================================

def predict_emotion(audio_file):

    feature = extract_features(
        audio_file
    )

    feature = feature.reshape(
        1,
        40,
        1
    )

    prediction = model.predict(
        feature
    )

    emotion_index = np.argmax(
        prediction
    )

    emotion = encoder.inverse_transform(
        [emotion_index]
    )

    print(
        "\nPredicted Emotion:",
        emotion[0]
    )

    return emotion[0]

# ============================================================
# EXAMPLE PREDICTION
# ============================================================

# Replace with your own audio file

TEST_AUDIO = "test.wav"

if os.path.exists(TEST_AUDIO):

    predict_emotion(TEST_AUDIO)

else:

    print(
        "\nPlace a test audio file "
        "named test.wav in the project folder "
        "for prediction."
    )

print("\nEmotion Recognition Project Completed")
