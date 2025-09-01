class ColorAdjustController {
  constructor() {
    this.elements = {
      redSlider: document.getElementById("red-slider"),
      greenSlider: document.getElementById("green-slider"),
      blueSlider: document.getElementById("blue-slider"),
      redValue: document.getElementById("red-value"),
      greenValue: document.getElementById("green-value"),
      blueValue: document.getElementById("blue-value"),
      rgbDisplay: document.getElementById("rgb-display"),
    };

    this.setupEventListeners();
  }

  setupEventListeners() {
    this.elements.redSlider.addEventListener("input", () => this.updateRGB());
    this.elements.greenSlider.addEventListener("input", () => this.updateRGB());
    this.elements.blueSlider.addEventListener("input", () => this.updateRGB());
  }

  async updateRGB() {
    const r = parseFloat(this.elements.redSlider.value);
    const g = parseFloat(this.elements.greenSlider.value);
    const b = parseFloat(this.elements.blueSlider.value);

    // update UI
    this.elements.redValue.textContent = r.toFixed(2);
    this.elements.greenValue.textContent = g.toFixed(2);
    this.elements.blueValue.textContent = b.toFixed(2);
    this.elements.rgbDisplay.textContent = `[${r.toFixed(2)}, ${g.toFixed(
      2
    )}, ${b.toFixed(2)}]`;

    // send POST to backend
    try {
      await fetch("/update_colors", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ red: r, green: g, blue: b }),
      });
    } catch (err) {
      console.error("Failed to update colors:", err);
    }
  }

  setRGBValues(r, g, b) {
    this.elements.redSlider.value = r;
    this.elements.greenSlider.value = g;
    this.elements.blueSlider.value = b;
    this.updateRGB();
  }
}

let controller;

function setPreset(r, g, b) {
  controller.setRGBValues(r, g, b);
}

document.addEventListener("DOMContentLoaded", () => {
  controller = new ColorAdjustController();
});
