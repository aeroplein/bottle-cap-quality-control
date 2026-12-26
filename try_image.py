"""Run the station's default model on image files, without a camera or Arduino.

    .venv\\Scripts\\python.exe try_image.py                    (the frames in samples\\ramp)
    .venv\\Scripts\\python.exe try_image.py path\\to\\frame.png
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('TORCH_HOME', str(ROOT / 'model-cache'))

from PIL import Image
from station_model import DETECTION_MODELS, Pilot

NAMES = {'AK': 'surface pit', 'HS': 'scratch', 'ZW': 'surface contamination'}
pilot = Pilot(DETECTION_MODELS[0])
print('Model:', pilot.name)
for path in [Path(a) for a in sys.argv[1:]] or sorted((ROOT / 'samples/ramp').glob('*.png')):
    image = Image.open(path).convert('RGB')
    result = pilot.predict(image)
    line = f"{path.name}: {'FAIL' if result['decision'] == 'defect' else 'PASS'}  score {result['score']:.3f}"
    if result['decision'] == 'defect':
        line += '  type: ' + NAMES.get(pilot.defect_type(image), 'unknown')
    print(line)
