import time
import tensorflow as tf
import numpy as np

print(f"TF: {tf.__version__}")
print(f"Devices: {tf.config.list_physical_devices()}")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

SIZE = 2000
REPS = 30

for device in ['/CPU:0', '/GPU:0']:
    try:
        with tf.device(device):
            x = tf.random.normal([SIZE, SIZE])
            _ = tf.matmul(x, x)
            t0 = time.time()
            for _ in range(REPS):
                tf.matmul(x, x)
            elapsed = (time.time() - t0) * 1000
        print(f"{device}: {elapsed:.0f}ms total, {elapsed/REPS:.1f}ms/op")
    except Exception as e:
        print(f"{device}: unavailable ({e})")

print("\n--- DT-style forward pass benchmark ---")
B, T, D = 32, 20, 128

model = tf.keras.Sequential([
    tf.keras.layers.Dense(D, activation='relu'),
    tf.keras.layers.Dense(D, activation='relu'),
    tf.keras.layers.Dense(D),
])

for device in ['/CPU:0', '/GPU:0']:
    try:
        with tf.device(device):
            x = tf.random.normal([B, T, D])
            _ = model(x, training=True)
            t0 = time.time()
            for _ in range(REPS):
                model(x, training=True)
            elapsed = (time.time() - t0) * 1000
        print(f"{device}: {elapsed:.0f}ms total, {elapsed/REPS:.1f}ms/op")
    except Exception as e:
        print(f"{device}: unavailable ({e})")
