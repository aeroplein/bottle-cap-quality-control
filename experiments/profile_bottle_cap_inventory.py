"""Read-only Real-IAD bottle-cap inventory; counts files, not independent objects."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from PIL import Image

root = Path.home() / 'Downloads' / 'bottle_cap' / 'bottle_cap'
counts = Counter()
sizes = Counter()
groups = defaultdict(set)
errors = []
for image in root.rglob('*.jpg'):
    p = image.relative_to(root).parts
    kind = p[1] if p[0] == 'NG' else 'OK'
    group = '/'.join(p[:-1])
    view = next((s for s in image.stem.split('_') if s in {'C1','C2','C3','C4','C5'}), 'unknown')
    mask = image.with_suffix('.png')
    counts[(kind, view, 'mask' if mask.is_file() else 'no_mask')] += 1
    groups[group].add(view)
    try:
        with Image.open(image) as im:
            sizes[(im.format, im.size, im.mode)] += 1
    except Exception as exc:
        errors.append([str(image), str(exc)])
print(json.dumps({'counts': {'/'.join(k): v for k, v in sorted(counts.items())},
                  'group_view_counts': dict(Counter(map(len, groups.values()))),
                  'sizes': {str(k): v for k, v in sizes.items()}, 'header_errors': errors}, indent=2))
