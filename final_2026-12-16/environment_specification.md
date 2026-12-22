# Environment specification

Acceptance used standalone Python 3.12.10 on Windows x64 and a virtual environment without system site packages. `install.ps1` installs the pinned direct dependencies and the working-environment constraints in `constraints.txt`. `pip check` passed. CPU torch 2.12.1 and torchvision 0.27.1 replaced the original CUDA 13.0 builds of the same version. The pip OpenCV 5.0.0.93 wheel replaces the Conda OpenCV 5.0.0 distribution. The original environment used Python 3.11.15. See `functional_validation_report.md` for behavior and limitations.
