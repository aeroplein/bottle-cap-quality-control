# Cap Inspection — 16 December 2026 version

The application files (`operator_panel.py`, `station.css`, `station.py`, `station_model.py`, `ramp_region.py`, `app.py`, `model_evaluation.py`) are the ones embedded in the final `CapInspection.exe` built on 16 December 2026. The only edit is the two model paths in `station_model.py`, which now point into `models/`. All other files, including the installer, models and Arduino sketches, come from the delivery package of 21 December.

Run `install.ps1`, then `start.ps1 -Cpu` (see `README.md`). The interface has English controls and a Turkish decision card.

`orijinal_exe/CapInspection.exe` is kept as a record. It only runs on the development computer, because it expects the project folder `C:\Projeler\interdisciplinary`.

## What has been verified
- Physical trials on 16 December were most likely run with an EXE build of that day. The records do not state which build handled each cap.
- The servo acknowledgement reading added in the final build has no recorded physical cap pass.
- This folder was checked in software only, without camera or Arduino.
- The JSON result files and `functional_validation_report.md` describe the 21 December package, whose panel differs from this one.
