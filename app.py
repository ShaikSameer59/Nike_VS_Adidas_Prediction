from pathlib import Path

import numpy as np
from flask import Flask, render_template, request
from keras.models import load_model
from PIL import Image, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "nike_adidas.keras"
IMG_SIZE = 120
CLASS_NAMES = ("Nike", "Adidas")
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. Run the notebook training cell first."
    )

model = load_model(MODEL_PATH)
if tuple(model.input_shape[1:]) != (IMG_SIZE, IMG_SIZE, 1):
    raise ValueError(
        f"Expected model input shape (None, {IMG_SIZE}, {IMG_SIZE}, 1), "
        f"got {model.input_shape}."
    )
if tuple(model.output_shape[1:]) != (len(CLASS_NAMES),):
    raise ValueError(
        f"Expected {len(CLASS_NAMES)} class outputs, got {model.output_shape}."
    )

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        error="That image is too large. Please choose an image smaller than 8 MB.",
    ), 413


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    prediction = None
    filename = None

    if request.method == "POST":
        image_file = request.files.get("image")
        if image_file is None or not image_file.filename:
            error = "Choose an image before asking for a prediction."
        else:
            filename = image_file.filename
            try:
                with Image.open(image_file.stream) as uploaded_image:
                    image = uploaded_image.convert("L").resize(
                        (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS
                    )
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                error = "We couldn't read that file as an image. Try a PNG, JPG, or WEBP."
            else:
                image_array = np.asarray(image, dtype=np.float32).reshape(
                    1, IMG_SIZE, IMG_SIZE, 1
                )
                scores = np.asarray(model.predict(image_array, verbose=0))[0]
                if scores.shape != (len(CLASS_NAMES),):
                    raise ValueError(
                        f"Model returned {scores.shape}; expected "
                        f"({len(CLASS_NAMES)},) class scores."
                    )
                predicted_index = int(np.argmax(scores))
                prediction = {
                    "brand": CLASS_NAMES[predicted_index],
                    "confidence": float(scores[predicted_index]) * 100,
                    "scores": [
                        {"brand": brand, "percent": float(score) * 100}
                        for brand, score in zip(CLASS_NAMES, scores)
                    ],
                }

    return render_template(
        "index.html",
        error=error,
        filename=filename,
        prediction=prediction,
    )


if __name__ == "__main__":
    app.run()
