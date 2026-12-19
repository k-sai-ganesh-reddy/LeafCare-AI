from pathlib import Path
import tensorflow as tf
root=Path(__file__).resolve().parent/'models'
model=tf.keras.models.load_model(root/'leafcare.keras',compile=False)
converter=tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations=[tf.lite.Optimize.DEFAULT]
output=converter.convert()
(root/'leafcare.tflite').write_bytes(output)
print('Converted bytes:',len(output))
