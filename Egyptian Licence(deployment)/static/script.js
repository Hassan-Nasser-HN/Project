// Frontend logic: send the image to the FastAPI backend and show the result.

const fileInput = document.getElementById("file-input");
const dropArea = document.getElementById("drop-area");
const dropText = document.getElementById("drop-text");
const previewImg = document.getElementById("preview");
const recognizeBtn = document.getElementById("recognize-btn");
const errorBox = document.getElementById("error-box");
const resultsSection = document.getElementById("results");

let selectedFile = null;

// ---------- Choosing an image ----------
function selectFile(file) {
  hideError();
  resultsSection.hidden = true;

  if (!file || !file.type.startsWith("image/")) {
    showError("Please choose an image file (JPG, PNG, ...).");
    return;
  }
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  previewImg.hidden = false;
  dropText.textContent = file.name + " (click to change)";
  recognizeBtn.disabled = false;
}

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

// Drag and drop
dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropArea.classList.add("dragging");
});
dropArea.addEventListener("dragleave", () => dropArea.classList.remove("dragging"));
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});

// ---------- Sending the image to the API ----------
recognizeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  hideError();
  recognizeBtn.disabled = true;
  recognizeBtn.textContent = "Processing...";

  const formData = new FormData();
  formData.append("file", selectedFile);   // the API expects a field named "file"

  try {
    const response = await fetch("/api/recognize", { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      // FastAPI sends errors as {"detail": "message"}
      showError(data.detail || "The server returned an error.");
      return;
    }
    showResult(data);
  } catch (error) {
    showError("Could not reach the server. Is it running?");
  } finally {
    recognizeBtn.disabled = false;
    recognizeBtn.textContent = "Recognize Plate";
  }
});

// ---------- Showing the result ----------
function showImage(imgId, dataUrl) {
  const img = document.getElementById(imgId);
  const figure = img.parentElement;
  if (dataUrl) {
    img.src = dataUrl;
    figure.hidden = false;
  } else {
    figure.hidden = true;
  }
}

function showResult(data) {
  resultsSection.hidden = false;

  // Status message (colour depends on data.status)
  const statusBox = document.getElementById("status-box");
  statusBox.textContent = data.message;
  statusBox.className = "status " + data.status;

  // Final plate text and confidence
  document.getElementById("plate-text").textContent = data.plate_text || "-";
  const conf = data.confidence;
  let confText = "";
  if (conf) {
    confText = "Plate confidence: " + (conf.plate * 100).toFixed(1) + "%";
    if (conf.characters_average !== undefined) {
      confText += " | Characters: average " + (conf.characters_average * 100).toFixed(1) +
                  "%, lowest " + (conf.characters_lowest * 100).toFixed(1) + "%";
    }
  }
  document.getElementById("confidence-text").textContent = confText;

  // Images (if no plate was found, show the uploaded image instead)
  const images = data.images || {};
  showImage("img-original", images.original_with_plate_box || previewImg.src);
  showImage("img-plate", images.plate_crop);
  showImage("img-chars", images.characters);

  // Table of characters
  const tableBody = document.getElementById("chars-table");
  tableBody.innerHTML = "";
  for (const item of data.characters) {
    const row = tableBody.insertRow();
    row.insertCell().textContent = item.position;
    const charCell = row.insertCell();
    charCell.textContent = item.character;
    charCell.className = "char-cell";
    row.insertCell().textContent = item.type;
    row.insertCell().textContent = (item.confidence * 100).toFixed(1) + "%";
  }

  resultsSection.scrollIntoView({ behavior: "smooth" });
}

// ---------- Errors ----------
function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}
function hideError() {
  errorBox.hidden = true;
}
