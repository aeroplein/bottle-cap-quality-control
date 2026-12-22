# Cap Inspection — Operator User Manual

## 1. Purpose and scope

This manual covers the station panel delivered in `final_2026-12-16`. It uses the application files embedded in the final 16 December EXE, with model paths adjusted for this package. The original EXE is retained under `orijinal_exe/` as a reference and depends on the original development location. Use the supplied scripts to run the portable copy.

The station detects a cap with an IR sensor, captures a camera frame, runs the selected model and sends a routing decision to the Arduino. The panel displays the decision and, when available, the predicted defect type. The operator remains responsible for checking the physical route and any jam.

The delivery was checked in software on CPU. Physical trials were most likely performed with an earlier Turkish EXE build. The final build's servo acknowledgement has no recorded physical cap trial. A software test alone does not verify the camera, wiring or mechanism.

## 2. What you need

- Windows x64, Python 3.11 or 3.12, internet access for dependency installation, and the complete extracted delivery folder.
- USB camera, Arduino with the supplied CapSorter sketch, IR sensor, two servos and a clear sorting ramp.
- Keep `models/`, `model-cache/`, `experiments/`, configuration files and all application files together. Keep the original package available for restoring missing files.

## 3. Install and start

Open PowerShell in the extracted delivery folder. Run the installer with an installed Python executable, adjusting the path to match your computer.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -Python 'C:\path\to\Python312\python.exe'
powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -Cpu
```

The installer creates `.venv` and installs the pinned dependencies. Installation was tested with Python 3.12.10. Without `-Python`, the installer tries `py -3.11`. The supplied installer is for the CPU setup. GPU use requires a compatible GPU-enabled PyTorch installation and has not been verified on a fresh machine.

Open `http://127.0.0.1:8501` in the browser. Keep the PowerShell window open while using the station. If the page does not open automatically, enter the address manually. Run the installer once per installation or when rebuilding the environment.

## 4. Hardware preparation

1. Stop the station and clear the ramp. Keep hands and loose objects away from the moving arms.
2. Open `arduino/CapSorter/CapSorter.ino` in Arduino IDE. Select the correct board and COM port, then upload. Close Serial Monitor before connecting the panel.
3. The sketch uses A0 for the active-low IR signal, D9 for the barrier and D10 for the selector. The serial speed is 115200 baud. Check the actual mechanism and servo supply before production.
4. The supplied sketch starts D9 at 79° (closed) and D10 at 79° (intact route). D9 opens to 135°. D10 selects 79° for intact/left and 141° for defective/right. These are commanded angles; verify clearances on the actual mechanism with an empty ramp. Stop if the arm presses against a wall or buzzes.
5. Position the camera so the full cap and its rim are visible at the sensor point. Use stable lighting and check focus. Keep the lens clean.

## 5. Panel controls

The panel uses English controls and a Turkish decision card. On the sidebar, choose the operating mode, inspection model, Arduino COM port and camera index. `Refresh ports` reloads the port list. Camera index defaults to 1; try another index while disconnected if the wrong camera appears.

| Control | Use |
|---|---|
| Operating mode | Choose `Automatic` for production or `Experiment` for labeled trials. |
| Inspection model | Choose `ResNet18`, `Combined OR` or `SuperSimpleNet`. |
| Arduino · 115200 baud | Select or enter the current COM port. It can change after reconnecting USB. |
| Camera index | Select the camera device. |
| Capture timeout (s) | Maximum time to find a usable frame after a sensor trigger. Default 5 s. |
| Accept release delay (ms) | Delay after an intact decision before sending its command. Default 250 ms. Changes apply to the next pass. |
| Accept command | Keep `1` with the supplied CapSorter sketch. `0` reverses the mapping and is intended for older controllers. |
| Camera preview only | Check the camera without connecting the Arduino. |
| Connect / Start inspection | Start inspection with the selected port and model. |
| Disconnect | Stop the station connection. Reset the ramp before reconnecting after an interrupted pass. |

The accept delay is separate from the Arduino's 250 ms selector settling time. The sketch waits for the selector before opening the barrier for 800 ms, then closes the barrier. It leaves the selector at its last target until the next decision.

## 6. Automatic production procedure

1. Clear the ramp and confirm the barrier and selector can move freely. Select `Automatic` and the required model.
2. Choose `Camera preview only` to check framing if needed. When the full rim is visible, select the Arduino port and `Start inspection`. Otherwise select the port and `Connect` directly.
3. Wait for `Automatic · Waiting for sensor`. Feed one cap at a time. The sensor sends a trigger; the panel collects new frames and selects a sharp, complete cap image. It then scores the image and sends the route command.
4. Watch the decision card and the physical outlet. `Sağlam` means intact, routed left with command 1. `Kusurlu` means defective, routed right with command 0. The predicted defect type appears below a defective decision when available.
5. Open `Decision frame` to inspect the selected image. For applicable models the expander also shows `ResNet18 input region`. Check recent history and counters before feeding the next cap.
6. Adjust `Accept release delay (ms)` between passes if the intact cap reaches the barrier too early or late. Change it in small steps and verify actual travel on an empty, safe ramp. Stop if caps jam or routes disagree.

The previous completed decision can remain visible while the next cap is being captured or after a timeout. Read the current status and recent history together. `Arduino D10 hedefi` confirms the target reported by the board when ACK is available. It does not measure shaft position or prove that a cap reached the outlet.

## 7. Experiment procedure

1. Select `Experiment`, choose the model and connect. Wait for `Select a cap`.
2. Select a previously registered `Physical cap` or `New cap`. For a new cap enter the marked ID using letters, digits, periods, underscores or hyphens. Select `Intact` or `Defective` as ground truth. For a defective cap select at least one defect type.
3. Select `Prepare pass` before placing the cap at the sensor. Wait for the ready message, then feed the cap.
4. After the decision, answer `Where did the cap go?` with `Intact`, `Defective`, `Jammed` or `Not observed`. Record the actual physical outcome. Use the same cap ID for repeat passes.
5. Prepare the next pass. The mode is locked during a pass. If a timeout occurs, retry the same cap or disconnect and reset the ramp. A trigger without a prepared label stops the experiment.

## 8. Reading results

`SON TAMAMLANAN KARAR` is the last completed decision. `Sağlam` and `Kusurlu` are the binary model outputs. The exploratory type classifier may show `Yüzey çukuru` (AK), `Çizik` (HS), `Yüzey kirlenmesi` (ZW), `Belirleniyor…`, `Tür belirsiz` or `Tür belirlenemedi`. A type prediction may be unavailable or uncertain. Inspect the image before relying on it.

`Score` and `Threshold` show the score and decision threshold. `Combined OR` also shows a `Surface` score and threshold. The score is not a calibrated probability. A warning about the default crop means the cap rim was unclear; review the decision frame.

`Attempts`, `Accepted`, `Rejected` and `Timeouts` summarize the current session. The table lists recent passes, including the decision, observed outcome when recorded, predicted type and time. Automatic mode does not ask for ground truth or record the physical outcome.

## 9. Model selection and limitations

- `ResNet18` uses a cap crop and a trained linear classifier. Check the crop and decision on representative local caps.
- `Combined OR` combines the ResNet18 score with a surface score. Either threshold can cause rejection.
- `SuperSimpleNet` is the legacy anomaly model. It rejected all images in the local pilot, including intact caps. Do not assume its performance on external datasets transfers to this station.

The defect-type classifier is exploratory. Software acceptance on two sample images does not establish production accuracy. Validate the selected model on representative, labeled local caps and check physical routing before relying on it.

## 10. Records and other workspaces

Station records and images are saved under `outputs/station/`. Keep these files with the session when reviewing a result. In `Experiment report`, select a session and review `First pass and all attempts`. Download passes and summary as CSV. The first row uses first attempts; the second includes repeats and retries. Jams count as failures in physical metrics, and unobserved outcomes are excluded from those metrics.

The `Workspace` selector also provides the following views.

- `Data collection` requires camera preview. Use `Capture frame`, choose the label and select `Save` to collect an image.
- `File analysis` lets you analyze an uploaded JPG, JPEG or PNG without routing a physical cap. This page does not use the model selected in the sidebar. It always uses the legacy SuperSimpleNet detector, which rejected all images in the local pilot.
- `Model evaluation` displays model evaluation information.
- `Speed measurement` accepts the distance between marks and travel time for a speed estimate.

Return to `Station` for live inspection. Disconnect before switching cameras or changing a locked setting.

## 11. Troubleshooting

| Symptom | Check and action |
|---|---|
| Panel does not start | Run `start.ps1 -Cpu` from PowerShell in the package folder. Check the error, `.venv` and installation result. Re-run the installer if dependencies are missing. |
| No COM port | Check the Arduino USB connection, refresh ports and select the current COM number. Close Arduino Serial Monitor and other programs using the port. |
| Wrong or missing camera | Disconnect, choose another camera index and use preview. Check lighting, focus and the full rim. |
| Capture timeout | No command was sent for that attempt. Check framing and focus. Retry the same cap or disconnect, clear and reset the ramp. |
| Blurry image | Improve lighting and focus or reduce cap movement at the inspection point. The station waits for a usable sharp frame within the timeout. |
| Inspection stopped or extra serial data | Stop feeding caps. Disconnect, check the sensor and ramp, reset the Arduino and reconnect only when clear. |
| D10 target unconfirmed | A command may already have been sent. Stop feeding caps and check the physical mechanism before resetting. |
| Servo does not move or jams | Stop the station and remove power safely. Check for obstruction, servo supply and the uploaded sketch. A reported target does not prove motion. Do not force the arm. |
| Wrong outlet | Stop feeding. Confirm `Accept command` is 1 and verify actual D10 positions and outlet clearance with an empty ramp. |

## 12. Shutdown and maintenance

Select `Disconnect`, wait for the camera and serial connection to stop, and clear the ramp. Stop the server with Ctrl+C in PowerShell. Isolate hardware power before adjusting the mechanism. Clean the lens and ramp, inspect the selector for contact with the side walls, and retain the session records for later review.

Keep the supplied model files and configuration together. Back up the package and records before changing firmware or settings. Recheck physical clearances and one labeled cap per route after any mechanical or firmware change.
