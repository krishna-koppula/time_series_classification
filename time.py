import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ⿡ Get dataset (simulate data)
num_samples = 5000
timesteps = 50  # Time steps per sample
features = 6    # Sensor features

# Generate synthetic time-series data
X = np.random.randn(num_samples, timesteps, features)

# Create labels (e.g., walking, running, sitting)
y_labels = np.random.choice(['Walking', 'Running', 'Sitting'], num_samples)

# Encode labels to integers
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_labels)

# One-hot encode labels for classification
y = tf.keras.utils.to_categorical(y)

# ⿢ Split into Train & Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ⿣ Build the LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(timesteps, features)),  # First LSTM layer
    Dropout(0.2),  # Dropout layer
    LSTM(32),  # Second LSTM layer
    Dense(16, activation='relu'),  # Dense layer
    Dense(y.shape[1], activation='softmax')  # Output layer for classification
])

# Compile the model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# ⿤ Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# ⿥ Evaluate & Predict
y_pred = model.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)
y_test_labels = np.argmax(y_test, axis=1)

# Print classification report
print(classification_report(y_test_labels, y_pred_labels, target_names=label_encoder.classes_))
