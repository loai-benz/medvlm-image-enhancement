"""Local-only reader for the separate OASIS-1 demonstration folder."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image


class MRIExamples:
    def __init__(self, folder):
        self.root = Path(folder)
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf8'))
        m = self.manifest
        self.examples = {x['id']: x for x in m['examples']}
        self.conditions = tuple(m['conditions'])
        if (m['dataset'] != 'OASIS-1' or m['version'] != 1 or m['slices'] != 9 or
            m['split'] != 'development' or len(self.examples) != 4 or
            len(set(self.conditions)) != 27 or self.conditions[0] != 'original'):
            raise ValueError("Unexpected MRI example pack")
        for name in (*self.examples, *self.conditions):
            if not name or not all(ch.isalnum() or ch in '_.' for ch in name) or name in ('.','..'):
                raise ValueError("Invalid case or method name")

    def load(self, case, condition):
        if case not in self.examples or condition not in self.conditions:
            raise ValueError('Select a valid MRI example and method')
        spec = self.examples[case]['stacks'][condition]
        folder = self.root / case / condition
        images = []
        for i in range(1, 10):
            with Image.open(folder / f'slice_{i:02d}.png') as im:
                if im.mode != 'L' or im.format != 'PNG':
                    raise ValueError('Expected a grayscale PNG')
                images.append(np.array(im))
        stack = np.stack(images)
        if list(stack.shape) != spec['shape'] or hashlib.sha256(stack.tobytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'Example pixels changed for {case} / {condition}')
        return stack
