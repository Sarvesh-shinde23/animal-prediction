import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import joblib
import pandas as pd
import numpy as np

# =============================
# 1. LOAD MODELS
# =============================
# A. Visual Model (YOLO)
try:
    vision_model = YOLO("best.pt") 
except:
    vision_model = None
    print("Warning: YOLO model not found. Visual detection disabled.")

# B. Predictive Model (Random Forest)
try:
    data_artifacts = joblib.load('hwc_risk_model.joblib')
    risk_model = data_artifacts['model']
    le_land = data_artifacts['le_land']
    le_season = data_artifacts['le_season']
    le_risk = data_artifacts['le_risk']
    PREDICTIVE_AVAILABLE = True
except:
    PREDICTIVE_AVAILABLE = False
    print("Warning: 'hwc_risk_model.joblib' not found. Run the training script first.")

HIGH_RISK_ANIMALS = {"leopard", "tiger", "lion", "cheetah", "elephant"}
BOX_COLOR = (0, 0, 255) 

# =============================
# 2. DASHBOARD CLASS
# =============================
class HWCDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Integrated HWC Monitor: Visual & Predictive")
        self.root.geometry("1200x700")

        self.cap = None
        self.running = False

        # --- LAYOUT ---
        # Left: Video Feed
        self.left_frame = tk.Frame(root, width=800, height=600)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(self.left_frame, text="[Video Feed]", bg="black", fg="white")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Right: Predictive Controls
        self.right_frame = tk.Frame(root, width=300, bg="#f0f0f0")
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        self._build_sidebar()
        self._build_controls()

    def _build_sidebar(self):
        """Builds the input form for Risk Prediction"""
        tk.Label(self.right_frame, text="📍 RISK FORECASTING", font=("Arial", 14, "bold"), bg="#f0f0f0").pack(pady=20)

        # Inputs for Prediction
        self.inputs = {}
        
        # Land Use Dropdown
        tk.Label(self.right_frame, text="Current Land Use:", bg="#f0f0f0").pack(anchor="w", padx=20)
        self.inputs['land'] = ttk.Combobox(self.right_frame, values=list(le_land.classes_))
        self.inputs['land'].current(0)
        self.inputs['land'].pack(fill=tk.X, padx=20, pady=5)

        # Season Dropdown
        tk.Label(self.right_frame, text="Season:", bg="#f0f0f0").pack(anchor="w", padx=20)
        self.inputs['season'] = ttk.Combobox(self.right_frame, values=list(le_season.classes_))
        self.inputs['season'].current(0)
        self.inputs['season'].pack(fill=tk.X, padx=20, pady=5)

        # Distance Sliders
        tk.Label(self.right_frame, text="Dist to Water (km):", bg="#f0f0f0").pack(anchor="w", padx=20)
        self.inputs['water'] = tk.Scale(self.right_frame, from_=0, to=20, orient=tk.HORIZONTAL, bg="#f0f0f0")
        self.inputs['water'].set(5)
        self.inputs['water'].pack(fill=tk.X, padx=20)

        tk.Label(self.right_frame, text="Dist to Village (km):", bg="#f0f0f0").pack(anchor="w", padx=20)
        self.inputs['village'] = tk.Scale(self.right_frame, from_=0, to=20, orient=tk.HORIZONTAL, bg="#f0f0f0")
        self.inputs['village'].set(2)
        self.inputs['village'].pack(fill=tk.X, padx=20)

        # Predict Button
        btn_predict = tk.Button(self.right_frame, text="⚠️ Analyze Risk", command=self.predict_risk, bg="orange", fg="white", font=("Arial", 11, "bold"))
        btn_predict.pack(pady=20, padx=20, fill=tk.X)

        # Result Label
        self.result_label = tk.Label(self.right_frame, text="Risk Level: ---", font=("Arial", 16, "bold"), bg="#f0f0f0", fg="gray")
        self.result_label.pack(pady=10)

    def _build_controls(self):
        control_frame = tk.Frame(self.left_frame)
        control_frame.pack(pady=10)
        ttk.Button(control_frame, text="Load CCTV Video", command=self.load_video).grid(row=0, column=0, padx=5)
        ttk.Button(control_frame, text="▶ Play", command=self.start).grid(row=0, column=1, padx=5)
        ttk.Button(control_frame, text="⏹ Stop", command=self.stop).grid(row=0, column=2, padx=5)

    # -----------------------------
    # PREDICTIVE LOGIC
    # -----------------------------
    def predict_risk(self):
        if not PREDICTIVE_AVAILABLE:
            messagebox.showerror("Error", "Model not loaded!")
            return

        # 1. Gather Data from GUI
        land = self.inputs['land'].get()
        season = self.inputs['season'].get()
        water = self.inputs['water'].get()
        village = self.inputs['village'].get()
        
        # 2. Encode Data
        try:
            land_code = le_land.transform([land])[0]
            season_code = le_season.transform([season])[0]
        except ValueError:
            messagebox.showerror("Error", "Invalid Category Selected")
            return

        # 3. Create DataFrame for Model
        # Columns must match training data: ['land_use_code', 'dist_to_water_km', 'dist_to_village_km', 'season_code', 'is_migration_route']
        # We assume 'is_migration_route' is 0 for basic test, or you can add a checkbox
        features = pd.DataFrame([[land_code, water, village, season_code, 1]], 
                                columns=['land_use_code', 'dist_to_water_km', 'dist_to_village_km', 'season_code', 'is_migration_route'])

        # 4. Predict
        prediction_code = risk_model.predict(features)[0]
        risk_label = le_risk.inverse_transform([prediction_code])[0]

        # 5. Update UI
        color = "green"
        if risk_label == "Medium": color = "orange"
        if risk_label == "High": color = "red"

        self.result_label.config(text=f"Risk Level: {risk_label.upper()}", fg=color)

    # -----------------------------
    # VIDEO LOGIC (Same as before)
    # -----------------------------
    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi")])
        if path:
            self.cap = cv2.VideoCapture(path)

    def start(self):
        if self.cap:
            self.running = True
            self.update_frame()

    def stop(self):
        self.running = False

    def update_frame(self):
        if not self.running or not self.cap: return
        ret, frame = self.cap.read()
        if not ret: 
            self.running = False
            return

        if vision_model:
            results = vision_model(frame, conf=0.25, verbose=False)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label = vision_model.names[cls_id].lower()
                    if label in HIGH_RISK_ANIMALS:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
                        cv2.putText(frame, f"{label.upper()}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2)

        # Convert to Tkinter image
        frame = cv2.resize(frame, (800, 500))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(frame))
        self.video_label.config(image=img)
        self.video_label.image = img
        self.root.after(30, self.update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    HWCDashboard(root)
    root.mainloop()