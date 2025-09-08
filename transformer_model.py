# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler
# import joblib
# import tensorflow as tf
# from tensorflow.keras import layers, models

# # Load dataset
# file_path = "kubernetes_performance_metrics_dataset.csv"
# df = pd.read_csv(file_path)

# # Select relevant features
# features = [
#     "cpu_allocation_efficiency",
#     "memory_allocation_efficiency",
#     "disk_io",
#     "network_latency",
#     "node_cpu_usage",
#     "node_memory_usage",
#     "node_temperature",
# ]

# df = df[features].dropna()
# # Use a subset for faster training
# df = df.head(500)

# # Scale features
# scaler = MinMaxScaler()
# scaled_data = scaler.fit_transform(df)
# joblib.dump(scaler, "scaler_k8s.pkl")

# seq_len = 20
# X, y = [], []
# for i in range(seq_len, len(scaled_data)):
#     X.append(scaled_data[i-seq_len:i])
#     y.append(scaled_data[i])
# X = np.array(X)
# y = np.array(y)

# # Build a simple transformer model
# inputs = layers.Input(shape=(seq_len, X.shape[2]))
# attn_output = layers.MultiHeadAttention(num_heads=2, key_dim=X.shape[2])(inputs, inputs)
# attn_output = layers.Add()([inputs, attn_output])
# attn_output = layers.LayerNormalization(epsilon=1e-6)(attn_output)
# ffn = layers.Dense(64, activation="relu")(attn_output)
# ffn = layers.Dense(X.shape[2])(ffn)
# ffn_output = layers.Add()([attn_output, ffn])
# ffn_output = layers.LayerNormalization(epsilon=1e-6)(ffn_output)
# pooled = layers.GlobalAveragePooling1D()(ffn_output)
# outputs = layers.Dense(X.shape[2])(pooled)
# model = models.Model(inputs=inputs, outputs=outputs)

# model.compile(optimizer="adam", loss="mse")
# model.fit(X, y, epochs=20, batch_size=32, verbose=0)

# model.save("transformer_k8s_model.h5")

















#CODEX CODE FOR PLOTS







import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load dataset
file_path = "kubernetes_performance_metrics_dataset.csv"
df = pd.read_csv(file_path)

# Select relevant features
features = [
    "cpu_allocation_efficiency",
    "memory_allocation_efficiency",
    "disk_io",
    "network_latency",
    "node_cpu_usage",
    "node_memory_usage",
    "node_temperature",
]

df = df[features].dropna()

# Use a subset for faster training
df = df.head(500)

# Scale features
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)
joblib.dump(scaler, "scaler_k8s.pkl")

seq_len = 20
X, y = [], []
for i in range(seq_len, len(scaled_data)):
    X.append(scaled_data[i - seq_len : i])
    y.append(scaled_data[i])
X = np.array(X)
y = np.array(y)

# Build a simple transformer model
inputs = layers.Input(shape=(seq_len, X.shape[2]))
attn_output = layers.MultiHeadAttention(
    num_heads=2,
    key_dim=X.shape[2],          # attention key dimension
    output_shape=X.shape[2]      # ensures same final dim for residual add
)(inputs, inputs)
attn_output = layers.Add()([inputs, attn_output])
attn_output = layers.LayerNormalization(epsilon=1e-6)(attn_output)

ffn = layers.Dense(64, activation="relu")(attn_output)
ffn = layers.Dense(X.shape[2])(ffn)
ffn_output = layers.Add()([attn_output, ffn])
ffn_output = layers.LayerNormalization(epsilon=1e-6)(ffn_output)

pooled = layers.GlobalAveragePooling1D()(ffn_output)
outputs = layers.Dense(X.shape[2])(pooled)
model = models.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer="adam", loss="mse")
model.fit(X, y, epochs=20, batch_size=32, verbose=0)

model.save("transformer_k8s_model.h5")

# Generate predictions and plot against actual values
predictions = model.predict(X, verbose=0)
actual = scaler.inverse_transform(y)
predicted = scaler.inverse_transform(predictions)

plt.figure(figsize=(10, 14))
for i, feature in enumerate(features):
    plt.subplot(len(features), 1, i + 1)
    plt.plot(actual[:, i], label="Actual")
    plt.plot(predicted[:, i], label="Predicted")
    plt.title(feature)
    plt.xlabel("Sample")
    plt.ylabel("Value")
    plt.legend()

plt.tight_layout()
plt.savefig("prediction_plot.png")
plt.close()
