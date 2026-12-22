# Cap Inspection delivery

Use Windows x64 and standalone Python 3.12.10. Python 3.11 was used in the original development environment, while this installer was tested with Python 3.12.10. Installation downloads CPU PyTorch and other pinned packages. From PowerShell in the extracted directory, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -Python 'C:\path\to\Python312\python.exe'
powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -Cpu
```

Open http://127.0.0.1:8501. The `-Cpu` switch temporarily selects CPU inference without editing the supplied CUDA configuration. Running without it retains the configured CUDA selection and requires a compatible GPU-enabled PyTorch installation. The provided installer installs the tested CPU packages. A fresh GPU installation was not tested.

The panel uses a USB camera and Arduino serial controller. Flash `arduino/CapSorter/CapSorter.ino`, select the matching COM port and camera, and calibrate the physical mechanism before use. The reference sketch is retained as a backup. Hardware operation was not exercised in acceptance testing.

Station records are stored in `outputs/station/`. Two representative sample images and the baseline and acceptance results are included for comparison. They do not establish inspection accuracy. The defect-type classifier is exploratory and its scores are not calibrated probabilities. Keep the bundled `model-cache` directory. If a backbone file is missing, restore it from the delivery archive.

For installation, hardware setup and operation, see the [Operator User Manual](CapInspection_User_Manual.pdf). The [screen reference](OPERATOR_SCREEN_NOTE.md) lists the mixed-language labels.

If startup fails, check the Python and package versions, run the launcher in PowerShell to read the error, and use `-Cpu` with the CPU installation. Do not copy a virtual environment from another machine.
