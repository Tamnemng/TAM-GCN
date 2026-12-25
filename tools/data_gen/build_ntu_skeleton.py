"""Dựng NTU60_CS_CLEAN.npz và NTU60_CV_CLEAN.npz từ zip skeleton gốc của ROSE Lab.

Cùng cách xử lý với gen_ntu_data.py, khác ở ba điểm: mẫu xếp theo tên file, bỏ mẫu
không có người, và lưu name_train/name_test để feeder ghép ảnh đúng theo tên.

Usage: python tools/data_gen/build_ntu_skeleton.py --zip nturgbd_skeletons_s001_to_s017.zip --out ../data/ntu
"""
import argparse, io, logging, os, sys, zipfile
from multiprocessing import Pool
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_ntu_data as G

TRAIN_SUBJECTS = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
MAX_T = 300
_Z = None


def _init(path):
    global _Z
    _Z = zipfile.ZipFile(path)
    logging.getLogger('ntu').setLevel(logging.ERROR)


def process(member):
    name = os.path.basename(member)[:-len('.skeleton')]
    lines = io.TextIOWrapper(_Z.open(member), 'utf-8').readlines()
    raw = G.parse_skeleton(name, lines, {}, logging.getLogger('ntu'))
    if raw['num_frames'] == 0:
        return name, None
    if len(raw['data']) == 1:
        joints, _ = G.get_one_actor_points(list(raw['data'].values())[0], raw['num_frames'])
    else:
        joints, _ = G.get_two_actors_points(raw)
        valid = np.where(joints.sum(axis=1) != 0)[0]
        if len(valid):
            joints = joints[valid]
    if not joints.any():
        return name, None
    first = np.where((joints[:, :75] != 0).any(1))[0]
    origin = joints[first[0] if len(first) else 0, 3:6].copy()
    joints = np.clip(joints - np.tile(origin, joints.shape[1] // 3), -2.0, 2.0) / 2.0
    return name, joints[:MAX_T].astype(np.float32)


def write(path, parts, T):
    """Ghi npz theo từng mẫu để không phải giữ mảng ~10 GB trong RAM."""
    with zipfile.ZipFile(path + '.tmp', 'w', zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for tag, items in parts.items():
            with z.open(f'x_{tag}.npy', 'w', force_zip64=True) as f:
                np.lib.format.write_array_header_1_0(
                    f, {'descr': '<f4', 'fortran_order': False, 'shape': (len(items), T, 150)})
                for _, j in tqdm(items, desc=f'{os.path.basename(path)} {tag}'):
                    x = np.zeros((T, 150), '<f4')
                    x[:len(j), :j.shape[1]] = j
                    f.write(x.tobytes())
            names = np.array([n for n, _ in items], dtype='U20')
            onehot = np.eye(60, dtype=np.float32)[[int(n[17:20]) - 1 for n in names]]
            for k, v in ((f'y_{tag}', onehot), (f'name_{tag}', names)):
                with z.open(k + '.npy', 'w') as f:
                    np.lib.format.write_array(f, v, allow_pickle=False)
    os.replace(path + '.tmp', path)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with zipfile.ZipFile(a.zip) as z:
        ms = sorted((m for m in z.namelist() if m.endswith('.skeleton')
                     and int(os.path.basename(m)[1:4]) <= 17), key=os.path.basename)
    if not ms:
        raise SystemExit('Không có file .skeleton S001-S017 trong zip')
    with Pool(a.workers, _init, (a.zip,)) as p:
        res = list(tqdm(p.imap(process, ms, chunksize=32), total=len(ms), desc='Skeleton'))
    good = [r for r in res if r[1] is not None]
    bad = [r[0] for r in res if r[1] is None]
    with open(f'{a.out}/dropped.txt', 'w') as f:
        f.write('\n'.join(bad))
    print(f'{len(good)} mẫu hợp lệ, bỏ {len(bad)} mẫu rỗng')
    T = max(len(j) for _, j in good)
    for split, is_train in (('CS', lambda n: int(n[9:12]) in TRAIN_SUBJECTS),
                            ('CV', lambda n: int(n[5:8]) in (2, 3))):
        write(f'{a.out}/NTU60_{split}_CLEAN.npz',
              {'train': [r for r in good if is_train(r[0])],
               'test': [r for r in good if not is_train(r[0])]}, T)


if __name__ == '__main__':
    main()
