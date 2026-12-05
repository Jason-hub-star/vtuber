"""Replace 07's default eye ink with source-drawn strips driven by the real skin rim."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from build import Asset, append_array, g, load_pinned, positions, probe, read, receivers, write_glb
from skin_crease_build import append

HERE = Path(__file__).resolve().parent
MATERIALS = ('07 traced upper eye ink', '07 traced lower eye ink')
OLD_SLOTS = ('F00_000_00_FaceEyeline_00_FACE', 'F00_000_00_FaceEyelash_00_FACE')


def source_ink(folder, size, style):
    manifest = read(folder / 'layer_manifest.json')
    paths = {part['raw_tag']: part['output_path'] for part in manifest['layers']}
    checks = read(folder / 'recomposition-v1/artifact_checks.json')
    stamps = {part['tag']: part['normalized_sha256'] for part in checks['parts']}
    y = np.arange(size[1])[:, None]
    for side, row in style['eyes'].items():
        tag = row['layer']
        path = load_pinned({'path': paths[tag], 'sha256': stamps[tag]})
        rgba = np.array(Image.open(path).convert('RGBA').resize(size, Image.Resampling.LANCZOS))
        x = np.arange(size[0])
        start, stop = row['x_bounds']
        top = np.interp(x, *np.asarray(row['upper_cut']).T)
        split = np.interp(x, *np.asarray(row['split']).T)
        # Keep the printed crease on the existing skin separate from the ink that moves.
        for is_upper, keep in enumerate(((top <= y) & (y < split), (split <= y) & (y <= row['lower_cut']))):
            ink = rgba.copy()
            ink[..., 3] *= keep & (start <= x) & (x <= stop)
            yield side, is_upper == 0, ink, stamps[tag]


def rim_branches(ring, xy, weld, rim_edges):
    if len(np.unique(weld[ring])) != len(ring):
        raise ValueError('The requested ring is not a single skin boundary')
    edges = np.sort(np.column_stack((weld[ring], np.roll(weld[ring], -1))), axis=1)
    if not all(tuple(edge) in rim_edges for edge in edges):
        raise ValueError('An attachment does not belong to the skin eye boundary')
    x = xy[ring, 0]
    ordered = np.roll(ring, -x.argmin())
    end = xy[ordered, 0].argmax()
    arcs = (ordered[:end + 1], np.r_[ordered[0], ordered[end:][::-1]])
    return sorted(arcs, key=lambda indices: xy[indices, 1].mean())


def front_surface(points, xyz, projected, triangles):
    # A short orthographic ray per strip vertex. Keep the z-buffer-facing hit.
    px = projected[triangles]
    lo, hi = px.min(axis=1), px.max(axis=1)
    depth = np.full(len(points), np.inf)
    for n, p in enumerate(points):
        neighborhood = np.flatnonzero(np.all((lo <= p) & (p <= hi), axis=1))
        a, b, c = px[neighborhood].transpose(1, 0, 2)
        u, v, p = b - a, c - a, p - a
        cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        det = cross(u, v)
        fitted = np.abs(det) > 1e-12
        uv = np.column_stack((cross(p[fitted], v[fitted]), cross(u[fitted], p[fitted]))) / det[fitted, None]
        weights = np.column_stack((1 - uv.sum(axis=1), uv))
        inside = (weights >= -1e-7).all(axis=1)
        z = xyz[triangles[neighborhood[fitted][inside]], 2]
        hits = (z * weights[inside]).sum(axis=1)
        if hits.size:
            depth[n] = hits.min()
    return depth


def strip(ink, ring, eye_xy, skin_states, config, placement, blink_keys, side, tip_setback):
    # The strip follows the two contours of the traced alpha, with only a small filter margin.
    visible = ink[..., 3] >= 22
    columns = np.flatnonzero(visible.any(axis=0))
    if not len(columns):
        raise ValueError('The original lash layer has no ink in the traced bounds')
    limits = [np.where(visible[:, x])[0][[0, -1]] for x in columns]
    x = np.arange(columns[0] - 2, columns[-1] + 3, dtype=float)
    top, bottom = [gaussian_filter1d(np.interp(x, columns, q), .8) for q in np.asarray(limits).T]
    # Extra transparent width preserves the source's soft edge when rasterized.
    band = np.linspace(top - 2, bottom + 2, 5).T
    coords = np.stack((np.broadcast_to(x[:, None], band.shape), band), axis=-1).reshape(-1, 2)
    order = np.argsort(eye_xy[ring, 0], kind='stable')
    ring = ring[order]
    rx = eye_xy[ring, 0]
    sections = np.clip(np.searchsorted(rx, x, side='right') - 1, 0, len(rx) - 2)
    a, b = sections, sections + 1
    w = np.clip((x - rx[a]) / np.maximum(rx[b] - rx[a], 1e-6), 0, 1)
    anchor = (1 - w[None, :, None]) * skin_states[:, ring[a]] + w[None, :, None] * skin_states[:, ring[b]]
    reg = config['registration']
    xy = -((coords - reg['source_mid']) * reg['scale'] + reg['native_mid'])
    depth_hit = front_surface(coords, *placement)
    # ponytail: using a rest ray and a fixed lift suits the local eye study.
    # Recompute pose surfaces if a larger expression range exposes a seam.
    anchor_z = np.repeat(anchor[0, :, 2], 5)
    z = np.minimum(anchor_z + .0005, depth_hit) - .00042
    # Only sweep back the wing outside the skin rim. Keep the neutral XY trace.
    outside = np.maximum(rx[0] - x, 0) if side == 'left' else np.maximum(x - rx[-1], 0)
    ramp = np.clip(outside / 27, 0, 1)
    z = np.minimum(z + np.repeat(tip_setback * ramp**2, 5), depth_hit - .00042)
    j = np.arange((len(x) - 1) * 5).reshape(-1, 5)[:, :-1].ravel()
    triangles = np.stack((j, j+5, j+1, j+1, j+5, j+6), axis=1).reshape(-1, 3)
    # Test triangle interiors as well as vertices. An edge of the skin rim can
    # pass in front of a whole strip triangle even when its corners clear it.
    interior = np.array([[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float)
    interior /= interior.sum(axis=1, keepdims=True)
    test_xy = (interior @ coords[triangles]).reshape(-1, 2)
    test_z = front_surface(test_xy, *placement).reshape(len(triangles), len(interior))
    needed = np.maximum(0., (z[triangles] @ interior.T - test_z + .00042).max(axis=1))
    lift = np.zeros_like(z)
    np.maximum.at(lift, triangles.ravel(), np.repeat(needed, 3))
    z -= lift
    rest = np.column_stack((xy, z))
    delta = np.repeat(anchor[1:] - anchor[0], 5, axis=1)
    x_over = (x - np.clip(x, rx[0], rx[-1])) * reg['scale']
    for blink in blink_keys:
        target = delta[blink]
        target[:, 0] += np.repeat(x_over * .75, 5)
        depth_y = rest[:, 1] - np.repeat(anchor[0, :, 1], 5)
        target[:, 1] -= depth_y * .66
    return coords, rest, delta, triangles


def write_material(doc, binary, out, ink, name):
    path = out / f'{name}.png'
    Image.fromarray(ink).save(path)
    data = path.read_bytes()
    binary.extend(b'\0' * (-len(binary) % 4))
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(data)})
    binary.extend(data)
    doc['images'].append({'bufferView': len(doc['bufferViews']) - 1, 'mimeType': 'image/png'})
    doc['textures'].append({'source': len(doc['images']) - 1})
    index = len(doc['materials'])
    doc['materials'].append({'name': name, 'alphaMode': 'BLEND', 'doubleSided': True,
                             'extensions': {'KHR_materials_unlit': {}},
                             'pbrMetallicRoughness': {'baseColorTexture': {'index': len(doc['textures']) - 1}}})
    return index


def main(config, trace, parent, decomposition, out, tip_setback_mm):
    spec, art = read(config), read(trace)
    base = read(parent / 'build.json')
    model = parent / 'avatar.glb'
    assert base['scope'] == 'Face-only' and base['status'] == 'PASS_GEOMETRY_ONLY'
    assert base['model_sha256'] == g.sha(model) and base['profile_sha256'] == g.sha(config)
    assert art['source_sha256'] == spec['source']['sha256'] == base['source_sha256']
    with Image.open(load_pinned(spec['source'])) as source:
        size = source.size
    asset = Asset(model)
    doc, binary = deepcopy(asset.doc), bytearray(asset.buffers[0])
    node = asset.nodes[spec['face_node']]
    mesh, parts = receivers(asset, spec)
    _, _, skin_tri, _, states = parts['skin']
    rg = spec['registration']
    if rg['axes'] != [[1, 0], [0, 1]]:
        raise ValueError('This trace is registered to the upright approval camera')
    project = lambda xyz: (-xyz[..., :2] - rg['native_mid']) / rg['scale'] + rg['source_mid']
    eye_xy = project(states[0])
    skin = asset.doc['skins'][node['skin']]
    world = probe.worlds(doc, {})
    matrices = np.array([world[i] for i in skin['joints']]) @ probe.existing.accessor_mat4(asset, skin['inverseBindMatrices'])
    head_node, = [i for i, n in enumerate(asset.nodes) if n.get('name') == spec['head_node']]
    head = skin['joints'].index(head_node)
    inv = np.linalg.inv(matrices[head])
    primitives = doc['meshes'][mesh]['primitives']
    names = [doc['materials'][p['material']]['name'] for p in primitives]
    slots = [names.index(name) for name in OLD_SLOTS]
    _, weld = np.unique(np.round(states[0], 6), axis=0, return_inverse=True)
    edges, counts = np.unique(np.sort(weld[skin_tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)], axis=1),
                              axis=0, return_counts=True)
    rim_edges = {tuple(edge) for edge in edges[counts == 1]}
    boundaries = read(HERE / '07-eye-boundaries.json')
    eyes = {eye['screen_side']: rim_branches(np.array(eye['skin_loop_vertex_ids']), eye_xy, weld, rim_edges)
            for eye in boundaries['eyes']}
    presets = {p['presetName']: p['binds'][0]['index']
               for p in doc['extensions']['VRM']['blendShapeMaster']['blendShapeGroups']
               if p['presetName'] in ('blink', 'blink_l', 'blink_r')}
    # The camera sees both the skin rim and the front of the pupil. Fit against both.
    surface, triangles = [states[0]], [skin_tri]
    for part in ('F00_000_00_EyeWhite_00_EYE', 'F00_000_00_EyeIris_00_EYE'):
        primitive = primitives[names.index(part)]
        joints, weights = map(np.asarray, asset.skin_payload(primitive, len(skin['joints'])))
        xyz = probe.deform(positions(asset, primitive['attributes']['POSITION']), joints, weights, matrices)
        triangles.append(np.asarray(asset.skin_attribute(primitive['indices'], 'indices')).reshape(-1, 3)
                         + sum(len(item) for item in surface))
        surface.append(xyz)
    xyz = np.concatenate(surface)
    place = (xyz, project(xyz), np.concatenate(triangles))
    sections = {True: [], False: []}
    for side, upper, ink, layer_hash in source_ink(decomposition, size, art):
        wink = presets['blink_r'] if side == 'left' else presets['blink_l']
        made = strip(ink, eyes[side][0 if upper else 1], eye_xy, states, spec, place,
                     (presets['blink'], wink), side, tip_setback_mm / 1000 if upper else 0)
        sections[upper].append((*made, ink, layer_hash))
    out.mkdir(exist_ok=False)
    details = {}
    for upper, slot, name in zip((True, False), slots, MATERIALS, strict=True):
        coords, rest, delta, triangles, ink, layer_hashes = zip(*sections[upper], strict=True)
        xy, xyz, deltas = np.concatenate(coords), np.concatenate(rest), np.concatenate(delta, axis=1)
        tris = np.concatenate([triangles[0], triangles[1] + len(rest[0])])
        # The two traces live in disjoint regions of the same source atlas.
        assert not np.any((ink[0][..., 3] > 0) & (ink[1][..., 3] > 0))
        atlas = np.where((ink[0][..., 3] > 0)[..., None], ink[0], ink[1])
        color_slot = write_material(doc, binary, out, atlas, name)
        vertex_count = len(xy)
        joints = np.tile(np.array([head, 0, 0, 0], dtype='<u2'), (vertex_count, 1))
        weights = np.tile(np.array([1, 0, 0, 0], dtype='<f4'), (vertex_count, 1))
        local = (np.column_stack((xyz, np.ones(vertex_count))) @ inv.T)[:, :3]
        attrs = {'POSITION': append_array(doc, binary, local),
                 'TEXCOORD_0': append(doc, binary, (xy + .5) / size, {'componentType': 5126, 'type': 'VEC2'}),
                 'JOINTS_0': append(doc, binary, joints, {'componentType': 5123, 'type': 'VEC4'}),
                 'WEIGHTS_0': append(doc, binary, weights, {'componentType': 5126, 'type': 'VEC4'})}
        keys = [{'POSITION': append_array(doc, binary, d @ inv[:3, :3].T)} for d in deltas]
        topology = append(doc, binary, tris.ravel(), {'componentType': 5125, 'type': 'SCALAR'})
        primitives[slot] = {'attributes': attrs, 'indices': topology, 'material': color_slot, 'targets': keys}
        details[name] = {'vertices': vertex_count, 'triangles': len(tris), 'source_layer_sha256': layer_hashes,
                         'coverage_alpha_px': int(np.count_nonzero(atlas[..., 3] > 127))}
    target = out / 'avatar.glb'
    write_glb(target, doc, binary)
    saved = Asset(target)
    assert saved.nodes == asset.nodes and saved.doc['skins'] == asset.doc['skins']
    assert saved.buffers[0].startswith(asset.buffers[0])
    assert all(a == b for i, (a, b) in enumerate(zip(saved.meshes[mesh]['primitives'],
                                                   asset.meshes[mesh]['primitives'], strict=True)) if i not in slots)
    (out / 'build.json').write_text(json.dumps({**base, 'model_sha256': g.sha(target), 'parent_sha256': g.sha(model),
        'trace_sha256': g.sha(trace), 'eyeliner_builder_sha256': g.sha(__file__), 'visible_additions': list(MATERIALS),
        'tip_setback_mm': tip_setback_mm,
        'traced_ink': details, 'human_review': 'UNREVIEWED'}, indent=2) + '\n')
    print('BUILT_TRACED_EYELINER', details)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ('config', 'trace', 'parent', 'decomposition', 'out'):
        cli.add_argument('--' + option, type=Path, required=True)
    cli.add_argument('--tip-setback-mm', type=float, default=0)
    main(**vars(cli.parse_args()))
