import os
import random
from collections import defaultdict
import numpy as np
from PIL import Image

def read_id_list(txt_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        ids = [x.strip() for x in f.read().splitlines() if x.strip()]
    return ids

def read_label(label_path):
    label = Image.open(label_path)
    arr = np.array(label)

    if arr.ndim == 3:
        raise RuntimeError(f"Expected a single-channel label image: {label_path}")

    return arr

class Dataset:

    def __init__(self, root, mode='val', shot=5, num_classes=6, image_ext='.tif', mask_ext='.png', min_support_pixels=50, max_items=None, seed=0, cache_dir_name='_sam3_binary_masks'):
        self.root = root
        self.mode = mode
        self.shot = shot
        self.num_classes = num_classes
        self.image_ext = image_ext
        self.mask_ext = mask_ext
        self.min_support_pixels = min_support_pixels
        self.seed = seed
        self.img_path = os.path.join(root, 'JPEGImages')
        self.mask_path = os.path.join(root, 'SegmentationClass')
        self.id_path = os.path.join(root, 'ImageSets')
        self.cache_mask_root = os.path.join(root, cache_dir_name)
        self.classes = set(range(1, num_classes + 1))
        txt_path = os.path.join(self.id_path, f'{mode}.txt')
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"{mode}.txt not found: {txt_path}")
        self.ids = read_id_list(txt_path)
        self._check_paths()
        self._filter_ids()
        self.cls_to_ids = self._map_cls_to_ids()
        self.fixed_support_ids = self._build_fixed_support_ids()
        self.support_pool_ids = set()
        for ids in self.fixed_support_ids.values():
            self.support_pool_ids.update(ids)
        self.ids = [img_id for img_id in self.ids if img_id not in self.support_pool_ids]
        if max_items is not None and max_items > 0:
            self.ids = self.ids[:max_items]
        print('=' * 80)
        print('[SAM3 FewShot Dataset]')
        print('root:', self.root)
        print('mode:', self.mode)
        print('image_ext:', self.image_ext)
        print('mask_ext:', self.mask_ext)
        print('num_classes:', self.num_classes)
        print('valid classes:', sorted(self.classes))
        print('query image count:', len(self.ids))
        print('shot:', self.shot)

    def _check_paths(self):
        for p in [self.img_path, self.mask_path, self.id_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Path does not exist: {p}")

    def _build_fixed_support_ids(self):
        fixed_support_ids = {}
        for cls in sorted(self.classes):
            candidates = list(self.cls_to_ids[cls])
            if len(candidates) < self.shot:
                raise RuntimeError(
                    f"Class {cls}: need {self.shot} supports, got {len(candidates)}."
                )
            rng = random.Random(self.seed + int(cls))
            rng.shuffle(candidates)
            fixed_support_ids[cls] = candidates[:self.shot]
        return fixed_support_ids

    def image_file(self, img_id):
        return os.path.join(self.img_path, img_id + self.image_ext)

    def mask_file(self, img_id):
        return os.path.join(self.mask_path, img_id + self.mask_ext)

    def binary_mask_file(self, img_id, cls):
        return os.path.join(self.cache_mask_root, f'class_{cls}', img_id + '.png')

    def _read_mask_by_id(self, img_id):
        path = self.mask_file(img_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing label: {path}")
        return read_label(path)

    def _valid_classes_in_mask(self, mask):
        values = set(np.unique(mask).tolist())
        cls_list = sorted(values & self.classes)
        return [int(x) for x in cls_list]

    def _filter_ids(self):
        new_ids = []
        for img_id in self.ids:
            img_file = self.image_file(img_id)
            mask_file = self.mask_file(img_id)
            if not os.path.exists(img_file):
                print(f'[WARN] image missing, skip: {img_file}')
                continue
            if not os.path.exists(mask_file):
                print(f'[WARN] mask missing, skip: {mask_file}')
                continue
            mask = read_label(mask_file)
            cls_list = self._valid_classes_in_mask(mask)
            if len(cls_list) == 0:
                print(f'[WARN] no valid class in mask, skip: {img_id}')
                continue
            new_ids.append(img_id)
        self.ids = new_ids

    def _map_cls_to_ids(self):
        cls_to_ids = defaultdict(list)
        for img_id in self.ids:
            mask = self._read_mask_by_id(img_id)
            for cls in sorted(self.classes):
                pixel_count = int(np.sum(mask == cls))
                if pixel_count >= self.min_support_pixels:
                    cls_to_ids[cls].append(img_id)
        return cls_to_ids

    def _make_binary_mask(self, img_id, cls):
        out_path = self.binary_mask_file(img_id, cls)
        if os.path.exists(out_path):
            return out_path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        mask = self._read_mask_by_id(img_id)
        binary = (mask == cls).astype(np.uint8) * 255
        Image.fromarray(binary).save(out_path)
        return out_path

    def _select_support_ids_for_query(self, id_q, cls):
        support_ids = list(self.fixed_support_ids[cls])
        support_ids = [x for x in support_ids if x != id_q]
        if len(support_ids) < self.shot:
            candidates = [x for x in self.cls_to_ids[cls] if x != id_q and x not in support_ids]
            support_ids.extend(candidates[:self.shot - len(support_ids)])
        return support_ids[:self.shot]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        id_q = self.ids[item]
        query_image_path = self.image_file(id_q)
        query_mask_path = self.mask_file(id_q)
        support_image_paths = {}
        support_mask_paths = {}
        for cls in sorted(self.classes):
            cur_support_ids = self._select_support_ids_for_query(id_q, cls)
            if len(cur_support_ids) == 0:
                continue
            support_image_paths[cls] = [self.image_file(x) for x in cur_support_ids]
            support_mask_paths[cls] = [self._make_binary_mask(x, cls) for x in cur_support_ids]
        return {'id_q': id_q, 'query_image_path': query_image_path, 'query_label_path': query_mask_path, 'support_image_paths': support_image_paths, 'support_mask_paths': support_mask_paths}
