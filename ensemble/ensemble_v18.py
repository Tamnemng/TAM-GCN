"""Ensemble TAM-GCN v18 + CTROGC-GCN cho NW-UCLA và NTU RGB+D 60.

    score = softmax(fusion) + alpha * softmax(GCN)

alpha được cố định trước (NW-UCLA 1.0, NTU 0.7 như trong khóa luận). --sweep chỉ để tham khảo:
alpha tốt nhất được chọn trên chính tập test nên không dùng làm kết quả báo cáo.

    python ensemble/ensemble_v18.py --dataset nucla  --weights <best_model.pt> --data_path ../data/nucla/skeleton --rgb_path ../data/nucla/ucla_fivefs/
    python ensemble/ensemble_v18.py --dataset ntu_cs --weights <best_model.pt> --npz_path ../data/ntu/NTU60_CS_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip
    python ensemble/ensemble_v18.py --dataset ntu_cv --weights <best_model.pt> --npz_path ../data/ntu/NTU60_CV_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'torchlight')]
from torchlight import import_class

PRESETS = {  # dataset: (config, alpha)
    'nucla': ('config/nucla/resnet_ontheflyv18.yaml', 1.0),
    'ntu_cs': ('config/ntu/resnet_ontheflyv18_CS_A100.yaml', 0.7),
    'ntu_cv': ('config/ntu/resnet_ontheflyv18_CV_A100.yaml', 0.7),
}
NUCLA_NAMES = ['Pick up with one hand', 'Pick up with two hands', 'Drop trash', 'Walk around', 'Sit down',
               'Stand up', 'Donning', 'Doffing', 'Throw', 'Carry']
SWEEP = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0, 3.0]


def parse_args():
    p = argparse.ArgumentParser(description='Ensemble v18 + CTROGC-GCN')
    p.add_argument('--dataset', required=True, choices=PRESETS)
    p.add_argument('--weights', required=True, help='checkpoint fusion v18')
    p.add_argument('--gcn_weights', help='mặc định: GCN nằm trong checkpoint fusion')
    p.add_argument('--data_path', help='thư mục skeleton NW-UCLA')
    p.add_argument('--npz_path', help='file .npz NTU')
    p.add_argument('--rgb_path', required=True)
    p.add_argument('--alpha', type=float, help='trọng số GCN')
    p.add_argument('--sweep', action='store_true', help='in thêm kết quả với nhiều alpha (chỉ tham khảo)')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_worker', type=int, default=2)
    p.add_argument('--output_dir', help='mặc định: ./results/ensemble_v18_<dataset>')
    a = p.parse_args()
    need = 'data_path' if a.dataset == 'nucla' else 'npz_path'
    if getattr(a, need) is None:
        p.error(f'--dataset {a.dataset} cần --{need}')
    if a.alpha is None:
        a.alpha = PRESETS[a.dataset][1]
    a.output_dir = a.output_dir or f'./results/ensemble_v18_{a.dataset}'
    return a


def load_state(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    return {k.split('module.')[-1]: v for k, v in state.items()}


def build_model(cfg, a):
    args = cfg['model_args']
    model = import_class(cfg['model'])(**{**args['resnet_args'], 'pretrained': False})
    model.ctrgcn = import_class('models.ctrgcn.Model')(**args['gcn_args'])
    model.load_state_dict(load_state(a.weights))          # strict: sai phiên bản là báo lỗi ngay
    if a.gcn_weights:
        model.ctrgcn.load_state_dict(load_state(a.gcn_weights))
    return model


def build_dataset(cfg, a):
    kw = dict(cfg['test_feeder_args'], rgb_path=a.rgb_path)
    if a.dataset == 'nucla':
        kw['rgb_path'] = os.path.join(a.rgb_path, '')
        kw['data_path'] = a.data_path
    else:
        kw['npz_path'] = a.npz_path
    ds = import_class(cfg['feeder'])(**kw)
    if a.dataset == 'nucla':
        # Feeder thay ảnh thiếu bằng ảnh đen, nên phải kiểm tra trước
        names = [d['file_name'] for d in ds.data_dict]
        lost = [n for n in names if not os.path.isfile(kw['rgb_path'] + n + '.png')]
        if lost:
            raise SystemExit(f'Thiếu {len(lost)}/{len(names)} ảnh trong {a.rgb_path}, ví dụ {lost[0]}.png')
    else:
        if ds.names is None:
            raise SystemExit('File .npz không có tên mẫu nên không ghép được đúng ảnh. '
                             'Hãy dựng lại bằng tools/data_gen/build_ntu_skeleton.py')
        names = [str(n) for n in ds.names]
    return ds, names


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding='utf-8')
    a = parse_args()
    with open(os.path.join(ROOT, PRESETS[a.dataset][0]), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    ds, names = build_dataset(cfg, a)
    model = build_model(cfg, a).to(dev).eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_worker)

    fusion, gcn, labels = [], [], []
    with torch.no_grad():
        for x, rgb, y in tqdm(loader, desc='Inference'):
            x, rgb = x.float().to(dev), rgb.float().to(dev)
            fusion.append(model(x, rgb).cpu().numpy())
            gcn.append(model.ctrgcn(x).cpu().numpy())
            labels.append(np.asarray(y))
    fusion, gcn, labels = map(np.concatenate, (fusion, gcn, labels))
    pf, pg = softmax(fusion), softmax(gcn)
    hits = {'CTROGC-GCN': pg.argmax(1) == labels, 'Fusion v18': pf.argmax(1) == labels,
            'Ensemble': (pf + a.alpha * pg).argmax(1) == labels}

    os.makedirs(a.output_dir, exist_ok=True)
    np.savez_compressed(f'{a.output_dir}/scores.npz', fusion=fusion, gcn=gcn, label=labels, name=np.array(names))
    with open(f'{a.output_dir}/per_class.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['label', 'action', 'samples', *hits])
        for c in range(fusion.shape[1]):
            m = labels == c
            if m.any():
                w.writerow([c, NUCLA_NAMES[c] if a.dataset == 'nucla' else f'A{c + 1:03d}', int(m.sum()),
                            *(f'{100 * h[m].mean():.2f}' for h in hits.values())])

    lines = [f'{a.dataset} | {len(labels)} mẫu | alpha = {a.alpha}']
    lines += [f'  {k:<11}: {100 * h.mean():.2f}% ({h.sum()}/{len(h)})' for k, h in hits.items()]
    if a.sweep:
        lines.append('  Sweep trên tập test, chỉ tham khảo:')
        lines += [f'    alpha {s:<4}: {100 * ((pf + s * pg).argmax(1) == labels).mean():.2f}%' for s in SWEEP]
    print('\n'.join(lines))
    with open(f'{a.output_dir}/summary.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
