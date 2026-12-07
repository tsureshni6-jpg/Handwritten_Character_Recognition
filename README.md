# Handwritten Digit Recognition — CodeAlpha Task 3

A web application that recognizes handwritten digits (0–9) using a CNN trained on the MNIST dataset. Users draw a digit on a canvas and receive a prediction with a confidence score.

## Requirements
- Python 3.10 or 3.11 recommended
- VS Code
- Internet connection for installing packages and downloading MNIST the first time

## 1. Open the project
Extract the ZIP file and open the `CodeAlpha_Handwritten_Character_Recognition` folder in VS Code.

## 2. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run this once in that terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## 3. Install packages
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train the CNN model
```powershell
python train.py
```
The script downloads MNIST automatically through Keras if it is not already cached, trains a CNN, evaluates it on the test set, and saves `models/mnist_cnn.keras`.

Training can take several minutes depending on your computer and internet connection. Do not close the terminal while it is training.

## 5. Start the web application
```powershell
python app.py
```
Open the local address printed in the terminal (normally http://127.0.0.1:5000) in your browser. Draw one digit and click **Recognize digit**.

Stop the server with `Ctrl+C`.

## Project structure
```text
CodeAlpha_Handwritten_Character_Recognition/
├── models/                  # Trained model is saved here
├── static/
│   ├── script.js            # Drawing and prediction interaction
│   └── style.css            # Application styling
├── templates/
│   └── index.html           # Web page
├── app.py                   # Flask application and prediction API
├── predict.py               # Image preprocessing and inference
├── train.py                 # MNIST CNN training and evaluation
├── requirements.txt
└── README.md
```

## Model overview
- Dataset: MNIST handwritten digits
- Input: 28 × 28 grayscale image
- Architecture: convolution + max pooling layers, dense layer, dropout, 10-class softmax output
- Evaluation: test accuracy and loss are printed after training

## Notes
- This is an educational machine-learning demonstration, not a production identity or document verification system.
- The model is trained for digits (0–9), not full alphabet characters or words.
- The `models/mnist_cnn.keras` file is generated after training and is not included in the ZIP.
- For GitHub, do not upload your `venv/` folder. The `.gitignore` file excludes it.
