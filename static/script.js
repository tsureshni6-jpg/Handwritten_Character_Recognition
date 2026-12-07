
const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");

const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");

const resultCharacter = document.getElementById("resultCharacter");
const resultConfidence = document.getElementById("resultConfidence");
const errorMessage = document.getElementById("errorMessage");

let drawing = false;

// Canvas settings
ctx.lineWidth = 15;
ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "white";

// Black background
function clearCanvas() {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    resultCharacter.textContent = "?";
    resultConfidence.textContent = "0%";
    errorMessage.textContent = "";
}

clearCanvas();

// Get mouse or touch position
function getPosition(event) {
    const rect = canvas.getBoundingClientRect();

    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    return {
        x: (event.clientX - rect.left) * scaleX,
        y: (event.clientY - rect.top) * scaleY
    };
}

// Start drawing
function startDrawing(event) {
    drawing = true;

    const position = getPosition(event);

    ctx.beginPath();
    ctx.moveTo(position.x, position.y);

    event.preventDefault();
}

// Draw character
function draw(event) {
    if (!drawing) return;

    const position = getPosition(event);

    ctx.lineTo(position.x, position.y);
    ctx.stroke();

    event.preventDefault();
}

// Stop drawing
function stopDrawing() {
    drawing = false;
    ctx.beginPath();
}

// Mouse events
canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", draw);
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointerleave", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

// Clear button
clearBtn.addEventListener("click", clearCanvas);

// Recognize character
predictBtn.addEventListener("click", async function () {

    errorMessage.textContent = "";

    const imageData = canvas.toDataURL("image/png");

    predictBtn.disabled = true;
    predictBtn.textContent = "Recognizing...";

    try {

        const response = await fetch("/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                image: imageData
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        resultCharacter.textContent = data.character;
        resultConfidence.textContent = data.confidence + "%";

    } catch (error) {

        errorMessage.textContent = error.message;

    } finally {

        predictBtn.disabled = false;
        predictBtn.textContent = "Recognize Character";

    }

});
