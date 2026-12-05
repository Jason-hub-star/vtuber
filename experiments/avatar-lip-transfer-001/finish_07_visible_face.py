"""Refine the visible 07 lip seam and remove source-hair residue on the cheek."""
import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from bake_face_color import lip_edges, replace_texture, sample, texture_pixels
from build import Asset, append_array, compare_areas, g, load_pinned, read, receivers, write_glb
from render import write
from surface_support import triangles_uv


def project(points, reg):
    return (-points[:, :2] - reg['native_mid']) @ np.asarray(reg['axes']) / reg['scale'] + reg['source_mid']


def seat_lips(basis, ring, reg, target_gap):
    xy = project(basis, reg)
    # Each corner joins a unique upper and lower seam. Pair the two sides
    # by increasing source X, including each morph-mapped skin split.
    sorted_ring = ring[np.argsort(xy[ring, 0])]
    corners = sorted_ring[[0, -1]]
    pairs = sorted_ring[1:-1].reshape(-1, 2)
    pairs = pairs[np.arange(len(pairs))[:, None], np.argsort(xy[pairs, 1], axis=1)]
    gap_before = xy[pairs[:, 1], 1] - xy[pairs[:, 0], 1]
    if np.any(gap_before < .15) or np.any(gap_before > 1.5):
        raise ValueError('Basis no longer has the verified 07 lip pairs')
    delta = np.zeros_like(basis)
    midpoint = basis[pairs].mean(axis=1)
    delta[pairs] = midpoint[:, None] - basis[pairs]
    # Allow a subpixel clearance for the two independent moving lip rims.
    clearance = np.minimum(gap_before, target_gap) * .5 * reg['scale']
    delta[pairs[:, 0], 1] += clearance
    delta[pairs[:, 1], 1] -= clearance
    _, weld = np.unique(np.round(basis, 6), axis=0, return_inverse=True)
    for i in pairs.ravel():
        delta[weld == weld[i]] = delta[i]
    if np.any(delta[corners]) or len(np.flatnonzero(np.linalg.norm(delta, axis=1))) < 30:
        raise ValueError('Did not apply the paired seam correction')
    return delta, gap_before


def cheek_patch(capture, camera, reg, size, out):
    picture = Image.open(capture/'real.png').convert('RGB')
    px = picture.height / camera['span']
    scale = px*reg['scale']
    center = np.array([picture.width/2, picture.height/2]) + px*(np.array(camera['center'])+reg['native_mid'])
    offset = center - scale*np.asarray(reg['source_mid'])
    transform = (scale, 0, offset[0], 0, scale, offset[1])
    source = np.array(picture.transform(size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC))
    skin = Image.open(capture/'skin.png').convert('L').transform(size, Image.Transform.AFFINE,
                                                                transform, Image.Resampling.BILINEAR)
    trace = Image.new('L', size)
    paint = ImageDraw.Draw(trace)
    paint.line([(493, 434), (495, 445), (502, 457), (510, 465), (520, 471), (532, 473), (539, 470)], fill=255, width=12)
    paint.line([(510, 470), (519, 478), (530, 480)], fill=255, width=10)
    paint.line([(734, 477), (745, 479), (755, 477), (760, 474)], fill=255, width=10)
    edit = np.array(trace) * (np.asarray(skin) >= 245)
    filled = cv2.inpaint(source, edit, 6, cv2.INPAINT_TELEA).astype(np.float32)
    opacity = gaussian_filter((edit > 0).astype(np.float32), 1.3)
    opacity *= np.asarray(skin) >= 245
    Image.fromarray(np.rint(opacity * 255).astype(np.uint8)).save(out/'cheek-repair-source-mask.png')
    return filled, np.repeat(opacity[..., None], 3, axis=2)


def repaint(image, uv, tri, projected, rgb, lip, cheek):
    result = image.copy()
    counts = {'lip': 0, 'cheeks': 0}
    for vertices, pixel, bary in triangles_uv({'uv': uv, 'tri': tri}, np.asarray(image.shape[:2][::-1])):
        if not len(pixel):
            continue
        points = projected[vertices]
        lo, hi = points.min(0), points.max(0)
        is_lip = lip and hi[0] >= 594 and lo[0] <= 680 and hi[1] >= 500 and lo[1] <= 530
        is_cheek = (cheek is not None and hi[1] >= 427 and lo[1] <= 491
                    and ((hi[0] >= 485 and lo[0] <= 548) or (hi[0] >= 726 and lo[0] <= 768)))
        if not (is_lip or is_cheek):
            continue
        xy = points[0] + bary @ (points[1:] - points[0])
        bx, by = xy.T
        u, v = pixel.T
        before = image[v, u, :3]
        if is_lip:
            # The real lip skin carries the original ink and lower highlight.
            # Fade to the inherited complexion away from this local rectangle.
            opacity = np.clip(np.minimum.reduce([bx-594, 681-bx, by-499, 531-by]) / 4, 0, 1)
            color = sample(rgb, xy)
            role = 'lip'
        else:
            pigment, shade = cheek
            opacity = sample(shade, xy)[:, 0]
            color = sample(pigment, xy)
            role = 'cheeks'
        changed = opacity >= 1/255
        alpha = opacity[changed, None]
        result[v[changed], u[changed], :3] = np.rint(before[changed] * (1-alpha) + color[changed] * alpha).astype(np.uint8)
        counts[role] += int(changed.sum())
    return result, counts


def main(profile, parent, baseline, out, treatment, seam_gap):
    spec, proof = read(profile), read(parent/'build.json')
    model = parent/'avatar.glb'
    assert proof['model_sha256'] == g.sha(model) and proof['profile_sha256'] == g.sha(profile)
    assert proof['active_mesh_nodes'] == ['Face'] and 'traced_ink' in proof
    assert proof['status'] == 'PASS_GEOMETRY_ONLY'
    source = np.asarray(Image.open(load_pinned(spec['source'])).convert('RGB'), dtype=np.float32)
    asset = Asset(model)
    mesh, parts = receivers(asset, spec)
    position, deltas, tri, linear, states = parts['skin']
    slot = spec['receivers']['skin']['primitive']
    original = asset.meshes[mesh]['primitives'][slot]
    reg = spec['registration']
    ring = np.asarray(spec['boundary_ids'])
    assert len(lip_edges(states[0], tri, ring)) == len(ring)
    lip, cheek = treatment in ('lip', 'both'), treatment in ('cheek', 'both')
    if lip and seam_gap is not None:
        if not .1 <= seam_gap <= .74:
            raise ValueError('Expected a subpixel seam gap within the verified 07 range')
        world_delta, gap = seat_lips(states[0], ring, reg, seam_gap)
    else:
        world_delta, gap = np.zeros_like(states[0]), np.array([])
    corrected = states[0] + world_delta
    doc, binary = deepcopy(asset.doc), bytearray(asset.buffers[0])
    prim = doc['meshes'][mesh]['primitives'][slot]
    oral = spec['controls']['mouth']['index']
    if seam_gap is not None and lip:
        local_displacement = np.linalg.solve(linear, world_delta[..., None])[..., 0]
        prim['attributes']['POSITION'] = append_array(doc, binary, position + local_displacement)
        prim['targets'][oral]['POSITION'] = append_array(doc, binary, deltas[oral] - local_displacement)
    material = original['material']
    image = texture_pixels(asset, asset.doc['materials'][material])
    uv = g.q.b.dense(asset, original['attributes']['TEXCOORD_0'], 'VEC2')
    out.mkdir(exist_ok=False)
    patch = cheek_patch(baseline, spec['render_camera'], reg, source.shape[:2][::-1], out) if cheek else None
    painted, counts = repaint(image, uv, tri, project(corrected, reg), source, lip, patch)
    if not np.any(painted != image):
        raise ValueError('No source color reached the specified skin receivers')
    replace_texture(doc, binary, material, painted)
    target = out/'avatar.glb'
    write_glb(target, doc, binary)
    saved = Asset(target)
    assert saved.nodes == asset.nodes and saved.doc['skins'] == asset.doc['skins']
    assert saved.doc['extensions'] == asset.doc['extensions'] and saved.buffers[0].startswith(asset.buffers[0])
    assert all(a == b for i, (a, b) in enumerate(zip(saved.meshes[mesh]['primitives'], asset.meshes[mesh]['primitives'], strict=True))
               if i != slot)
    new_states = receivers(saved, spec)[1]['skin'][-1]
    region = tri[np.any(np.isin(tri, np.flatnonzero(np.linalg.norm(world_delta, axis=1))), axis=1)]
    folds, worst = 0, 1.
    if seam_gap is not None and lip:
        assert np.max(np.abs(new_states[oral+1] - states[oral+1])) < 1e-7
        for pose in range(1, len(states)):
            for mouth in np.linspace(0, 1, 11):
                if pose == oral+1 and mouth != 0:
                    continue
                for weight in np.linspace(0, 1, 5):
                    before = states[pose] * weight + states[0] * (1-weight) + (states[oral+1]-states[0])*mouth
                    after = new_states[pose] * weight + new_states[0] * (1-weight) + (new_states[oral+1]-new_states[0])*mouth
                    n, ratio = compare_areas(before, after, region)
                    folds += n
                    worst = min(worst, ratio)
    report = {'treatment': treatment, 'ink_and_skin_texel_visits': counts, 'new_fold_samples': folds,
              'minimum_area_ratio': worst, 'maximum_original_seam_gap_source_px': float(gap.max()) if len(gap) else None,
              'new_target_seam_gap_source_px': seam_gap if lip else None,
              'cheek_capture_sha256': {name: g.sha(baseline/name) for name in ('real.png','skin.png')} if cheek else None}
    write(out/'build.json', {**proof, 'status': 'PASS_GEOMETRY_ONLY' if not folds else 'FAIL_LIP_FOLDS',
                            'model_sha256': g.sha(target), 'parent_sha256': g.sha(model),
                            'face_fidelity': report, 'source_face_builder_sha256': g.sha(__file__), 'human_review':'UNREVIEWED'})
    print(report)
    if folds:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile','parent','baseline','out'):
        parser.add_argument('--'+name.replace('_','-'), required=True, type=Path)
    parser.add_argument('--treatment', choices=('both','lip','cheek'), default='both')
    parser.add_argument('--seam-gap', type=float)
    main(**vars(parser.parse_args()))
