# Flow Sense

Flow Sense combines the three existing traffic-safety projects into one Flask application:

- wrong-way vehicle detection via tracked direction movement;
- illegal-parking detection via stationary tracked vehicles; and
- emergency-vehicle priority alerts when a custom model detects an ambulance, police vehicle, or fire truck.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`, upload a traffic video, select the expected traffic direction, and run the integrated analysis. The browser displays the annotated output and incident counts.

The default `yolo11n.pt` model is downloaded by Ultralytics on first use and recognises standard vehicle classes. To enable emergency-specific detections, put a compatible custom model on disk and set `FLOWSENSE_MODEL` to its path before starting the app.

## Source projects consolidated

- `Wrong-Way-Detection` — tracked vehicle direction concept
- `illegal-Parking-Detection` — stationary-vehicle/parking concept
- `Smart-Traffic-Management-System-with-Emergency-Vehicle-Prioritization` — emergency priority concept
