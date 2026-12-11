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

## Visit online (free)
Link: Streamlit https://share.google/ylQKLNSoZnuE948d8

## Notes

- The model is trained on synthetic data (for demonstration / teaching), not on plant measurements.
- Replace `assets/intro.mp4` to change the 3-second welcome video.
