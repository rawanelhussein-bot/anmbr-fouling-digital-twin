# AnMBR Membrane Fouling Digital Twin

Streamlit app that estimates membrane resistance (Darcy's law), forecasts time-to-cleaning and raises a cleaning alert for an anaerobic membrane bioreactor (AnMBR).

## Run locally

**Windows:** double-click `run_windows.bat`

**macOS / Linux:** `./run_mac_linux.sh`

Or manually:

```bash
pip install -r requirements.txt
streamlit run anmbr_fouling.py
```

## Deploy online (free)

1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, choose the repo and set the main file to `app.py`.

## Notes

- The model is trained on synthetic data (for demonstration / teaching), not on plant measurements.
- Replace `assets/intro.mp4` to change the 3-second welcome video.
