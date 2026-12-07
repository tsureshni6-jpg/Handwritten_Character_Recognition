from flask import Flask, render_template, request, jsonify
from PIL import Image
from predict import predict_character
import base64
import io

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        image_data = data.get("image")

        if not image_data:
            return jsonify({
                "error": "Please draw a character first."
            }), 400

        # Decode image
        image_data = image_data.split(",")[1]

        image_bytes = base64.b64decode(image_data)

        image = Image.open(io.BytesIO(image_bytes))

        # Predict character
        character, confidence = predict_character(image)

        return jsonify({

            "character": character,

            "confidence": confidence,

            "message": "Prediction successful"

        })

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception("Prediction error")

        return jsonify({
            "error": "Prediction failed. Please try again."
        }), 500


if __name__ == "__main__":

    app.run(debug=True)