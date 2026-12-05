"""Check actual eyeliner visibility, continuous blink geometry, and all nine review poses."""
import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build import Asset, ROOT, g, load_pinned, positions, probe, read
from check_07_source_edges import capture, raster
from render import write
from repair_blink_hinges import projected_area
from trace_07_eyeliner import HERE, MATERIALS, OLD_SLOTS, source_ink

POSES = [(yaw, pitch) for pitch in (10, 0, -10) for yaw in (-24, 0, 25)]
BASELINE_INK = [*OLD_SLOTS, '07 source lash wings']
FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'


def geometry(path, spec):
    asset = Asset(path)
    node = asset.nodes[spec['face_node']]
    skin = asset.doc['skins'][node['skin']]
    group = {p['presetName']: p['binds'][0]['index'] for p in
             asset.doc['extensions']['VRM']['blendShapeMaster']['blendShapeGroups']
             if p['presetName'] in ('blink', 'blink_l', 'blink_r')}
    world = probe.worlds(asset.doc, {})
    matrices = np.array([world[j] for j in skin['joints']]) @ probe.existing.accessor_mat4(asset, skin['inverseBindMatrices'])
    checks = {}
    for part in asset.meshes[node['mesh']]['primitives']:
        name = asset.doc['materials'][part['material']]['name']
        if name not in MATERIALS:
            continue
        attrs = part['attributes']
        joints, weights = map(np.asarray, asset.skin_payload(part, len(skin['joints'])))
        xyz = probe.deform(positions(asset, attrs['POSITION']), joints, weights, matrices)
        blended = np.sum(matrices[joints] * weights[:, :, None, None], axis=1)
        raw = np.array([positions(asset, target['POSITION']) for target in part['targets']])
        delta = np.einsum('nij,tnj->tni', blended[:, :3, :3], raw)
        triangles = np.asarray(asset.skin_attribute(part['indices'], 'indices')).reshape(-1, 3)
        basis = projected_area(xyz, triangles)
        # The viewer combines blink by applying both excess wink values on top
        # of the common blink, so validate the same mixing contract.
        area_min, folds, count = np.inf, 0, 0
        for b, l, r, m in itertools.product(np.linspace(0, 1, 11), *[np.linspace(0, 1, 5)]*3):
            evaluated = (xyz + b * delta[group['blink']] + max(l-b, 0) * delta[group['blink_l']]
                         + max(r-b, 0) * delta[group['blink_r']] + m * delta[spec['controls']['mouth']['index']])
            ratio = projected_area(evaluated, triangles) / basis
            area_min = min(area_min, float(ratio.min()))
            folds += int((ratio <= 0).sum())
            count += 1
        checks[name] = {'blink_wink_and_mouth_combinations': count, 'flipped_triangle_samples': folds,
                        'lowest_front_area_fraction': round(area_min, 5)}
    assert set(checks) == set(MATERIALS)
    return checks


def wan_for_poses():
    sys.path.insert(0, str(ROOT/'apps/model-review'))
    from serve import apply_wan_grid, wan_frames, verified_file
    config = read(ROOT/'apps/model-review/reviews/07-ear-lip.json')
    picks = {}
    views = {str(i): {'pose': {'yaw': yaw, 'pitch': pitch}} for i, (yaw, pitch) in enumerate(POSES)}
    def image(label, record):
        verified_file(ROOT, record)
        picks[label] = {**record, 'path': str(record['path'])}
        return label
    wan_frames(config, image, views, {}, '/evidence')
    apply_wan_grid(config, image, views, {}, '/evidence')
    return {pose: picks[views[str(i)]['wan']['url']] for i, pose in enumerate(POSES)}


def main(run, previous, decomposition, hair_mask, out):
    spec = read(HERE/'07.json')
    trace = read(HERE/'07-eyeliner-trace.json')
    source = Image.open(load_pinned(spec['source'])).convert('RGB')
    candidate = run/'render-lashes/site/candidate'
    out.mkdir(exist_ok=False)
    old, new = out/'before-capture', out/'after-capture'
    capture(previous, old, [(0, 0)], material_groups={'ink': BASELINE_INK})
    capture(candidate, new, POSES, material_groups={'ink': list(MATERIALS)})
    ink = {side: np.zeros((source.height, source.width), dtype=np.uint8) for side in ('left', 'right')}
    for side, _, rgba, _ in source_ink(decomposition, source.size, trace):
        ink[side] = np.maximum(ink[side], rgba[..., 3])

    rasters = [raster(p/'0:0/ink.png', 'L') for p in (old, new)]
    h, w = rasters[0].shape
    assert read(previous/'view.json')['faceCamera'] == read(candidate/'view.json')['faceCamera'] == spec['render_camera']
    scale = h/spec['render_camera']['span']
    center = np.array([w/2, h/2]) + scale*(np.array(spec['render_camera']['center']) + spec['registration']['native_mid'])
    pixel_ratio = scale*spec['registration']['scale']
    bounds = (455, 350, 809, 441)
    transform = (pixel_ratio, 0, center[0]-pixel_ratio*spec['registration']['source_mid'][0],
                 0, pixel_ratio, center[1]-pixel_ratio*spec['registration']['source_mid'][1])
    # Project the GLB captures back into source pixels using the pinned camera.
    op = [(np.asarray(Image.fromarray(a).transform(source.size, Image.Transform.AFFINE, transform,
                                                    Image.Resampling.BILINEAR)) >= 128) for a in rasters]
    exposed = np.array(Image.open(hair_mask).convert('RGBA').resize(source.size))[:, :, 3] < 64
    scores = {}
    for side, expected_alpha in ink.items():
        expected = expected_alpha >= 128
        zone = (cv2.dilate(expected.astype('uint8'), np.ones((19, 19), np.uint8)) > 0) & exposed
        trimmed = expected & zone
        core = (cv2.erode(expected.astype('uint8'), np.ones((5, 5), np.uint8)) > 0) & exposed
        overlap, missing = [], []
        for found in op:
            overlap.append(round(float((trimmed & found).sum() / (trimmed | (found & zone)).sum()), 4))
            missing.append(int((core & ~found).sum()))
        scores[side] = {'visible_ink_iou_before_after': overlap, 'missing_core_source_pixels_before_after': missing}

    comparison = Image.new('RGB', (1540, 176), '#28232a')
    d = ImageDraw.Draw(comparison)
    font = ImageFont.truetype(FONT, 21)
    draw = [source]
    for p in (old, new):
        draw.append(Image.open(p/'0:0/real.png').convert('RGB').transform(source.size, Image.Transform.AFFINE,
                                                                         transform, Image.Resampling.BICUBIC))
    for i, (label, frame) in enumerate(zip(('승인 원화', '이전 07', '눈선 교체 07'), draw, strict=True)):
        offset = 8 + 512*i
        d.text((offset, 6), label, fill='white', font=font)
        comparison.paste(frame.crop(bounds).resize((500, 129), Image.Resampling.LANCZOS), (offset, 36))
    comparison.save(out/'eye-line-comparison.png')

    frames = wan_for_poses()
    sheet = Image.new('RGB', (3*333, 3*300), '#28232a')
    d = ImageDraw.Draw(sheet)
    for i, ((yaw, pitch), frame) in enumerate(frames.items()):
        x, y = i % 3*333, i // 3*300
        model = Image.open(new/f'{yaw}:{pitch}/real.png').convert('RGB')
        wan = Image.open(ROOT/frame['path']).convert('RGB')
        d.text((x+5, y+3), f'{yaw:+}° / {pitch:+}°   07', fill='white', font=font)
        sheet.paste(model.crop((395, 337, 816, 512)).resize((323, 134), Image.Resampling.LANCZOS), (x+5, y+26))
        d.text((x+5, y+163), 'Wan 참고', fill='white', font=font)
        sheet.paste(wan.crop((237, 166, 485, 248)).resize((323, 107), Image.Resampling.LANCZOS), (x+5, y+190))
    sheet.save(out/'eye-line-nine-poses.png')

    path = run/'face-lashes/avatar.glb'
    checks = geometry(path, spec)
    report = {'model_sha256': g.sha(path), 'source_sha256': spec['source']['sha256'],
              'before_sha256': read(previous/'view.json')['model']['sha256'], 'visible_source_trace_scores': scores,
              'front_projected_motion_checks': checks, 'wan_frames': {f'{a}:{b}': v for (a, b), v in frames.items()},
              'human_review': 'PENDING', 'scope': 'Visible traced eye ink, excluding source hair; Wan used for poses only'}
    write(out/'eye-line-check.json', report)
    print(scores, checks)
    for side, pair in scores.items():
        before, after = pair['visible_ink_iou_before_after']
        if after <= before or pair['missing_core_source_pixels_before_after'][1] != 0:
            raise SystemExit(f'{side} eye trace failed overlap improvement or retained a gap in the ink core')
    if any(row['flipped_triangle_samples'] for row in checks.values()):
        raise SystemExit('An eyeliner triangle flipped during a blink/wink/mouth mix')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'previous', 'decomposition', 'hair_mask', 'out'):
        cli.add_argument('--'+name.replace('_','-'), type=Path, required=True)
    main(**vars(cli.parse_args()))
