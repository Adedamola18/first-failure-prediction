"""Cut 3D assets out of the Jelly Canvas screenshots and make the white background transparent."""
import sys
import numpy as np
from PIL import Image
SRC = sys.argv[1]
CROPS = {  # name: (screenshot, left, top, right, bottom)
    'sphere-yellow-small': (3, 262, 98, 385, 205),
    'sphere-yellow-big': (3, 100, 565, 300, 775),
    'plus-blue-cursor': (3, 995, 385, 1345, 772),
    'star-orange': (5, 935, 315, 1335, 705),
    'curve-line': (5, 400, 112, 825, 255),
    'cube-blue': (7, 92, 235, 360, 525),
    'sphere-yellow': (7, 435, 245, 680, 500),
    'triangle-orange': (7, 765, 240, 1030, 490),
    'torus-blue': (7, 1090, 250, 1380, 490),
    'arrows-trio': (9, 990, 220, 1390, 605),
    'stack-layers': (11, 555, 260, 900, 705),
    'bubble-blue': (19, 515, 80, 675, 225),
    'ruler-yellow': (19, 515, 330, 685, 455),
    'bucket-orange': (19, 530, 550, 660, 705),
    'trophy-star': (21, 325, 200, 620, 610),
    'box-blue': (21, 925, 495, 1060, 630),
    'play-yellow': (21, 1205, 185, 1325, 300),
    'bust-blue': (22, 105, 260, 225, 385),
    'bust-yellow': (22, 790, 260, 910, 385),
    'bust-orange': (22, 105, 495, 227, 620),
    'rocket-blue': (28, 925, 195, 1365, 585),
    'cursor-click': (28, 385, 570, 445, 660),
    'spheres-trio': (20, 1145, 570, 1335, 725),
    'spheres-pair': (16, 1275, 620, 1375, 740),
}
for name, (n, l, t, r, b) in CROPS.items():
    a = np.asarray(Image.open(f'{SRC}/{n}.png').convert('RGB').crop((l, t, r, b))).astype(float)
    diff = 255 - a.min(axis=2)
    alpha = np.clip(diff / 38.0, 0, 1)
    rgb = np.where(alpha[..., None] > 0, (a - (1 - alpha[..., None]) * 255) / np.maximum(alpha[..., None], 1e-3), 255)
    out = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
    img = Image.fromarray(out, 'RGBA')
    img = img.crop(img.getbbox())
    img.save(f'{name}.png')
    assert img.size[0] > 20 and img.size[1] > 20, name
print('cut', len(CROPS))
