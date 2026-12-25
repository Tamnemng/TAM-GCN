"""Dựng bộ NW-UCLA đã xử lý, chạy được ngay:
  <out>/skeleton/<sample>/<sample>.json    (data_path)
  <out>/ucla_fivefs_openpose/<sample>.png  (rgb_path, ST-ROI 480x480, cắt theo OpenPose)
  <out>/ucla_fivefs/<sample>.png           (rgb_path khi dùng --pose yolo)
  <out>/frames5/<sample>_<i>.jpg           (5 frame gốc, để cắt lại không cần tải lại)

Ảnh gốc (16.8 GB) được đọc theo luồng, không lưu xuống đĩa. Nếu frames5 đã đủ thì chỉ cắt lại.
Usage:
  python tools/data_gen/build_nucla.py --skeleton_zip all_sqe.zip --openpose_zip openpose_nucla.zip --out ../data/nucla
  python tools/data_gen/build_nucla.py --skeleton_zip all_sqe.zip --pose yolo --out ../data/nucla
"""
import argparse, io, json, os, pickle, re, sys, tarfile, time, zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from PIL import Image

BASE = 'https://users.eecs.northwestern.edu/~jwa368/data/multiview_action.tgz.part-a'
# Thứ tự 20 khớp Kinect v1 (KHÔNG phải COCO): đầu, cổ tay trái/phải, cổ chân trái/phải
JOINTS = [3, 6, 10, 14, 18]
# Cùng thứ tự bộ phận trong OpenPose COCO-18
OP_JOINTS = [0, 7, 4, 13, 10]
OP_ACTION = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 8, 8: 9, 9: 11, 10: 12}
OP_SHIFT = 1        # frame OpenPose i ứng với ảnh RGB thứ i + 1
OP_MAX_GAP = 5      # khớp bị mất thì lấy từ frame gần nhất, cách tối đa 5 frame
P, L, CHUNK = 96, 5, 8 << 20


def fetch(url, a, b):
    for k in range(12):
        try:
            r = requests.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=(15, 60))
            if r.status_code == 206 and len(r.content) == b - a + 1:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(30, 2 ** k))
    raise IOError(f'Tải lỗi {url} {a}-{b}')


class Stream(io.RawIOBase):
    """Tải song song các khúc nhưng trả ra đúng thứ tự (đệm tối đa `ahead` khúc)."""
    def __init__(self, workers=8, ahead=32):
        self.jobs = deque()
        for c in 'abcdefghijklmnop':
            n = int(requests.head(BASE + c, allow_redirects=True, timeout=30).headers['Content-Length'])
            self.jobs += [(BASE + c, a, min(a + CHUNK, n) - 1) for a in range(0, n, CHUNK)]
        self.total, self.done = len(self.jobs), 0
        self.ex, self.q, self.ahead, self.buf = ThreadPoolExecutor(workers), deque(), ahead, memoryview(b'')

    def readable(self):
        return True

    def readinto(self, out):
        if not len(self.buf):
            while self.jobs and len(self.q) < self.ahead:
                self.q.append(self.ex.submit(fetch, *self.jobs.popleft()))
            if not self.q:
                return 0
            self.buf = memoryview(self.q.popleft().result())
            self.done += 1
        n = min(len(out), len(self.buf))
        out[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        return n


def crop(img, x, y):
    x, y = int(x) - P // 2, int(y) - P // 2
    return img.crop((x, y, x + P, y + P))          # PIL tự đệm đen ngoài biên


def load_yolo(path):
    """{mẫu: (số frame, 5 khớp x,y)}; NaN là không phát hiện được."""
    out = {}
    for name, p in pickle.load(open(path, 'rb')).items():
        p = p[:, JOINTS].astype(float)
        p[(p <= 1).all(-1)] = np.nan
        out[name] = p
    return out


def load_openpose(path, yolo, log):
    out = {k: np.full_like(v, np.nan) for k, v in yolo.items()}
    seen = set()
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            g = re.search(r'S(\d+)A(\d+)E(\d+)V(\d+)_(\d+)_keypoints\.json$', m)
            if not g:
                continue
            s, a, e, v, i = map(int, g.groups())
            name, i = f'a{OP_ACTION[a]:02d}_s{s:02d}_e{e - 1:02d}_v{v:02d}', i + OP_SHIFT
            people = json.loads(z.read(m))['people']
            if name not in out or i >= len(out[name]) or not people:
                continue
            k = np.array([p['pose_keypoints_2d'] for p in people], float).reshape(len(people), 18, 3)
            k[k[..., 2] <= 0] = np.nan
            # Nhiều người: lấy người cao nhất trong ảnh (gần camera nhất)
            y = np.nan_to_num(k[..., 1], nan=-1)
            tall = [np.ptp(q[q >= 0]) if (q >= 0).any() else 0 for q in y]
            out[name][i] = k[int(np.argmax(tall))][OP_JOINTS, :2]
            seen.add(name)
    log['no_openpose_used_yolo'] = sorted(set(yolo) - seen)
    for name in log['no_openpose_used_yolo']:
        out[name] = yolo[name]
    return out


def build(name, images, n, pose, img_dir, max_gap, log):
    """images: 5 ảnh tại các frame floor(i*n/5) (công thức 19 trong khóa luận)."""
    canvas = Image.new('RGB', (P * L, P * L))
    for i, img in enumerate(images):
        j = int(i * n / L)
        for p in range(L):
            ok = np.where(~np.isnan(pose[:, p, 0]))[0]
            k = ok[np.abs(ok - j).argmin()] if len(ok) else None
            if k is None or abs(k - j) > max_gap:
                log['black_cells'].append(f'{name}:{i}:{p}')
                continue
            if k != j:
                log['nearest_pose_used'].append(f'{name}:{i}:{p}')
            canvas.paste(crop(img, *pose[k, p]), (i * P, p * P))
    canvas.save(f'{img_dir}/{name}.png')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--skeleton_zip', required=True)
    ap.add_argument('--pose', choices=['openpose', 'yolo'], default='openpose', help='nguồn tọa độ 2D để cắt ảnh')
    ap.add_argument('--openpose_zip', help='openpose_nucla.zip của MMNet')
    ap.add_argument('--yolo_pkl', default='result/nucla/nwucla_yolo_2d_skeletons.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.pose == 'openpose' and not a.openpose_zip:
        ap.error('--pose openpose cần --openpose_zip')
    img_dir = f'{a.out}/ucla_fivefs' + ('_openpose' if a.pose == 'openpose' else '')
    for d in (f'{a.out}/skeleton', f'{a.out}/frames5', img_dir):
        os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(a.skeleton_zip) as z:
        for m in z.namelist():
            s = os.path.basename(m)[:-5]
            if re.fullmatch(r'a\d\d_s\d\d_e\d\d_v\d\d', s):
                os.makedirs(f'{a.out}/skeleton/{s}', exist_ok=True)
                with open(f'{a.out}/skeleton/{s}/{s}.json', 'wb') as f:
                    f.write(z.read(m))
    log = {'black_cells': [], 'nearest_pose_used': [], 'no_openpose_used_yolo': []}
    yolo = load_yolo(a.yolo_pkl)
    pose = yolo if a.pose == 'yolo' else load_openpose(a.openpose_zip, yolo, log)
    gap = OP_MAX_GAP if a.pose == 'openpose' else 10 ** 6
    raw = lambda s, i: f'{a.out}/frames5/{s}_{i}.jpg'
    done = set()

    def cut(s):
        images = [Image.open(raw(s, i)).convert('RGB') for i in range(L)]
        build(s, images, len(pose[s]), pose[s], img_dir, gap, log)
        done.add(s)

    if all(os.path.isfile(raw(s, i)) for s in pose for i in range(L)):
        print('frames5 đã đủ, chỉ cắt lại ảnh', flush=True)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(cut, pose))
    else:
        download(a.workers, pose, raw, cut, done)
    log['missing'] = sorted(set(pose) - done)
    with open(f'{a.out}/build_log_{a.pose}.json', 'w') as f:
        json.dump(log, f, indent=1)
    print('XONG', len(done), 'thiếu', len(log['missing']), '| ô mượn pose', len(log['nearest_pose_used']),
          '| ô đen', len(log['black_cells']), '| mẫu thiếu OpenPose', len(log['no_openpose_used_yolo']))


def download(workers, pose, raw, cut, done):
    cur, frames, t0, src = None, [], time.time(), Stream(workers)

    def flush():
        if cur not in pose or not frames:
            return
        if cur in done:
            raise RuntimeError(f'{cur} bị ngắt quãng trong tar')
        if len(frames) != len(pose[cur]):
            raise RuntimeError(f'{cur}: {len(frames)} ảnh nhưng {len(pose[cur])} pose')
        frames.sort(key=lambda f: f[0])
        for i in range(L):
            with open(raw(cur, i), 'wb') as f:
                f.write(frames[int(i * len(frames) / L)][1])
        cut(cur)
        if len(done) % 20 == 0:
            print(f'{len(done)}/{len(pose)} mẫu | tải {src.done}/{src.total} | {(time.time()-t0)/60:.1f} phút', flush=True)

    with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode='r|gz') as t:
        for m in t:
            p = m.name.split('/')
            if len(p) != 4 or not p[1].startswith('view_'):
                continue
            s = f'{p[2]}_v{int(p[1][5:]):02d}'
            if s != cur:
                flush()
                cur, frames = s, []
            g = re.match(r'frame_(\d+)_.*_rgb\.jpg$', p[3])
            if g and s in pose:
                frames.append((int(g[1]), t.extractfile(m).read()))
        flush()


if __name__ == '__main__':
    main()
