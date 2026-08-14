import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import sys
import numpy as np

# Monkeypatch compatibility for newer numpy versions with tensorflowjs
np.object = object
np.bool = np.bool_
np.typeDict = np.sctypeDict

# Monkeypatch compat.v1 estimator for tensorflow 2.16+
import tensorflow as tf
import tensorflow.compat.v1 as tf_compat_v1

# Monkeypatch python.training.tracking.data_structures for tensorflow 2.16+
from types import ModuleType
import tensorflow.python.trackable.data_structures as ds
tracking_mod = ModuleType("tensorflow.python.training.tracking")
tracking_mod.data_structures = ds
sys.modules["tensorflow.python.training.tracking"] = tracking_mod

class MockExporter:
    def __init__(self, *args, **kwargs):
        pass

class MockEstimator:
    Exporter = MockExporter

tf_compat_v1.estimator = MockEstimator
sys.modules['tensorflow.compat.v1'].estimator = MockEstimator
tf.compat.v1.estimator = MockEstimator
tf.compat.v1._tfmw_wrapped_module.estimator = MockEstimator

def convert_model():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(BASE_DIR, "model", "mask_detector.h5")
    output_dir = os.path.join(BASE_DIR, "model", "tfjs_model")

    if not os.path.exists(input_path):
        print(f"Error: Could not find model at {input_path}")
        sys.exit(1)

    print("Importing tensorflowjs...")
    try:
        import tensorflowjs
    except ImportError:
        print("tensorflowjs is not installed. Installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflowjs"])
        import tensorflowjs

    print("Converting Keras model using Python API...")
    try:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print("Loading Keras model...")
        model = tf.keras.models.load_model(input_path)
        
        print("Saving converted model...")
        tensorflowjs.converters.save_keras_model(model, output_dir)
        print(f"Success! TensorFlow.js model saved to: {output_dir}")
    except Exception as e:
        print(f"An error occurred during conversion: {e}")
        sys.exit(1)

if __name__ == "__main__":
    convert_model()
