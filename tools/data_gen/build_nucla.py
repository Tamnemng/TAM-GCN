"""Dựng bộ NW-UCLA đã xử lý, chạy được ngay:
  <out>/skeleton/<sample>/<sample>.json   (data_path)
  <out>/ucla_fivefs/<sample>.png          (rgb_path, ST-ROI 480x480)
  <out>/frames5/<sample>_<i>.jpg          (5 frame gốc, để cắt lại khi cần)

Ảnh gốc (16.8 GB) được đọc theo luồng, không lưu xuống đĩa.
Usage: python tools/data_gen/build_nucla.py --skeleton_zip all_sqe.zip --out ../data/nucla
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


def build(name, frames, pose, out, log):
    frames.sort(key=lambda f: f[0])
    n, valid = len(frames), np.where(pose.any((1, 2)))[0]
    if n != len(pose):
        log['frame_count_mismatch'][name] = [n, len(pose)]
    canvas = Image.new('RGB', (P * L, P * L))
    for i in range(L):
        j = min(int(i * n / L), n - 1)
        img = Image.open(io.BytesIO(frames[j][1])).convert('RGB')
        with open(f'{out}/frames5/{name}_{i}.jpg', 'wb') as f:
            f.write(frames[j][1])
        k = j if n == len(pose) else round(j * (len(pose) - 1) / max(1, n - 1))
        if len(valid) == 0:
            log['no_pose'].append(name)
            break
        if not pose[k].any():                       # YOLO trượt -> lấy frame gần nhất
            k = valid[np.abs(valid - k).argmin()]
            log['nearest_pose_used'].append(f'{name}:{i}')
        for p, q in enumerate(JOINTS):
            x, y = pose[k][q]
            if x > 1 or y > 1:
                canvas.paste(crop(img, x, y), (i * P, p * P))
    canvas.save(f'{out}/ucla_fivefs/{name}.png')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--skeleton_zip', required=True)
    ap.add_argument('--pose', default='result/nucla/nwucla_yolo_2d_skeletons.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    for d in ('skeleton', 'ucla_fivefs', 'frames5'):
        os.makedirs(f'{a.out}/{d}', exist_ok=True)
    with zipfile.ZipFile(a.skeleton_zip) as z:
        for m in z.namelist():
            s = os.path.basename(m)[:-5]
            if re.fullmatch(r'a\d\d_s\d\d_e\d\d_v\d\d', s):
                os.makedirs(f'{a.out}/skeleton/{s}', exist_ok=True)
                with open(f'{a.out}/skeleton/{s}/{s}.json', 'wb') as f:
                    f.write(z.read(m))
    pose = pickle.load(open(a.pose, 'rb'))
    log = {'frame_count_mismatch': {}, 'nearest_pose_used': [], 'no_pose': []}
    done, cur, frames, t0 = set(), None, [], time.time()
    src = Stream(a.workers)

    def flush():
        if cur in pose and frames:
            if cur in done:
                raise RuntimeError(f'{cur} bị ngắt quãng trong tar')
            build(cur, frames, pose[cur], a.out, log)
            done.add(cur)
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
    log['missing'] = sorted(set(pose) - done)
    json.dump(log, open(f'{a.out}/build_log.json', 'w'), indent=1)
    print('XONG', len(done), 'thiếu', len(log['missing']), 'lệch số frame', len(log['frame_count_mismatch']),
          'mượn pose', len(log['nearest_pose_used']), 'không pose', len(log['no_pose']))


if __name__ == '__main__':
    main()
