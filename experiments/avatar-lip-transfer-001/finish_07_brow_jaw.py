"""Restore 07 source brow pigment and add a portable lower-face ink shell."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from bake_face_color import replace_texture, texture_pixels
from build import Asset, append_array, compare_areas, g, load_pinned, positions, probe, read, receivers, write_glb
from finish_07_visible_face import project
from render import write
from skin_crease_build import append
from surface_support import triangles_uv
from trace_07_eyeliner import front_surface

OUTLINE = '07 lower jaw ink'
BROWS = 'F00_000_00_FaceBrow_00_FACE'


def brow_pigment(asset, primitive, matrices, reg, folder, size):
    paths = {p['raw_tag']: p['output_path'] for p in read(folder/'layer_manifest.json')['layers']}
    stamps = {p['tag']: p['normalized_sha256'] for p in read(folder/'recomposition-v1/artifact_checks.json')['parts']}
    combined = Image.new('RGBA', size)
    layers = {}
    for name in ('eyebrow-r','eyebrow-l'):
        layer = load_pinned({'path':paths[name], 'sha256':stamps[name]})
        rgba = Image.open(layer).convert('RGBA').resize(size, Image.Resampling.LANCZOS)
        combined.alpha_composite(rgba)
        layers[name] = np.asarray(rgba)[...,3]
    source_rgba = np.array(combined, dtype=np.float32)
    source_rgba[...,:3] *= source_rgba[...,3,None] / 255
    attrs = primitive['attributes']
    joints, weights = map(np.asarray, asset.skin_payload(primitive, len(matrices)))
    xyz = probe.deform(positions(asset, attrs['POSITION']), joints, weights, matrices)
    xy = project(xyz, reg)
    tri = np.asarray(asset.skin_attribute(primitive['indices'], 'indices')).reshape(-1,3)
    coverage = {}
    for name, mask in layers.items():
        sample_pixels = np.argwhere(mask >= 128)[:, ::-1]
        coverage[name] = round(float(np.isfinite(front_surface(sample_pixels, xyz, xy, tri)).mean()),4)
    if min(coverage.values()) < .95:
        raise ValueError('Existing moving brow geometry does not reach this source')
    original = texture_pixels(asset, asset.doc['materials'][primitive['material']])
    width, height = np.array(original.shape[:2][::-1]) * 2
    result = np.zeros((height, width, 4), dtype=np.uint8)
    uv = g.q.b.dense(asset, attrs['TEXCOORD_0'], 'VEC2')
    for verts, px, bc in triangles_uv({'uv':uv,'tri':tri}, np.array([width,height])):
        if not len(px):
            continue
        point = xy[verts[0]] + bc @ (xy[verts[1:]]-xy[verts[0]])
        rgba = np.column_stack([map_coordinates(source_rgba[...,c], point[:,::-1].T, order=1, mode='constant') for c in range(4)])
        alpha = rgba[:,3,None]
        rgb = rgba[:,:3] * 255 / np.maximum(alpha, 1)
        result[px[:,1], px[:,0]] = np.rint(np.c_[rgb,alpha]).clip(0,255).astype(np.uint8)
    if np.count_nonzero(result[...,3] >= 128) < 1000:
        raise ValueError('Expected a continuous source eyebrow projection')
    return result, {name:{'sha256':stamps[name],'neutral_surface_coverage': coverage[name]} for name in layers}


def shell(asset, doc, binary, primitive, position, basis, tri, reg, width):
    attrs = primitive['attributes']
    normal = g.q.b.dense(asset, attrs['NORMAL'], 'VEC3')
    xy = project(basis, reg)
    # Keep the jaw local; fade the line into the original cheek above it.
    t = np.clip((xy[:,1]-483)/62,0,1)
    weight = t*t*(3-2*t)
    support = tri[np.any(weight[tri]>0,axis=1)]
    outline = {name:attrs[name] for name in ('JOINTS_0','WEIGHTS_0')}
    outline['POSITION'] = append_array(doc,binary,position + width*normal*weight[:,None])
    outline['COLOR_0'] = append(doc,binary,np.column_stack((np.ones_like(position),weight)),
                                {'componentType':5126,'type':'VEC4'})
    indices = append(doc,binary,support[:,::-1].ravel(),{'componentType':5125,'type':'SCALAR'})
    rgb = ((np.array([89,39,38])/255 + .055)/1.055)**2.4
    material = len(doc['materials'])
    doc['materials'].append({'name':OUTLINE, 'alphaMode':'BLEND','doubleSided':False,
        'extensions':{'KHR_materials_unlit':{}},'pbrMetallicRoughness':{'baseColorFactor':[*rgb,1.]}})
    return {'attributes':outline,'indices':indices,'material':material,'targets':deepcopy(primitive['targets'])}, len(support)


def chin_adjust(states, tri, matrices, reg, strength):
    x, y = project(states[0], reg).T
    window = np.interp(x,[610,620,625,630,635,640,645,650,657,666],[0,0,1.2,3.2,4.5,4.5,2.7,1.5,.2,0])
    lower = np.clip((y-560)/24,0,1)
    front = np.clip((-states[0,:,2]-.028)/.033,0,1)
    moved = np.zeros_like(states[0])
    moved[:,1] = -reg['scale'] * window * lower**2 * front * strength
    live = np.flatnonzero(moved[:,1])
    affected = tri[np.any(np.isin(tri,live),axis=1)]
    for state in states:
        failures,_ = compare_areas(state,state+moved,affected)
        if failures:
            raise ValueError('The local chin arc folded a live expression')
    local = np.linalg.solve(matrices,moved[...,None])[...,0]
    return local,moved,{'mesh_vertices':len(live),'max_displacement_mm':float(np.abs(moved).max()*1000)}


def main(profile, parent, decomposition, out, jaw_mm, chin):
    spec, base = read(profile), read(parent/'build.json')
    model = parent/'avatar.glb'
    assert base['model_sha256']==g.sha(model) and base['profile_sha256']==g.sha(profile)
    assert base['scope']=='Face-only' and base['status']=='PASS_GEOMETRY_ONLY'
    assert base['face_fidelity']['new_fold_samples']==0
    with Image.open(load_pinned(spec['source'])) as im:
        size = im.size
    asset = Asset(model)
    mesh, parts = receivers(asset,spec)
    node=asset.nodes[spec['face_node']]
    skin=asset.doc['skins'][node['skin']]
    world=probe.worlds(asset.doc,{})
    matrices=np.array([world[i] for i in skin['joints']])@probe.existing.accessor_mat4(asset,skin['inverseBindMatrices'])
    doc, binary = deepcopy(asset.doc), bytearray(asset.buffers[0])
    primitives = doc['meshes'][mesh]['primitives']
    brow, = (primitive for primitive in primitives if doc['materials'][primitive['material']]['name']==BROWS)
    atlas, brow_proof = brow_pigment(asset,brow,matrices,spec['registration'],decomposition,size)
    replace_texture(doc,binary,brow['material'],atlas)
    count = 0
    position,_,tri,linear,states=parts['skin']
    skin_slot = spec['receivers']['skin']['primitive']
    chin_proof = None
    outline_basis = states[0]
    if chin:
        local,moved,chin_proof=chin_adjust(states,tri,linear,spec['registration'],chin)
        position = position + local
        outline_basis = outline_basis + moved
        primitives[skin_slot]['attributes']['POSITION'] = append_array(doc,binary,position)
    if jaw_mm:
        if not .35 <= jaw_mm <= 2.3:
            raise ValueError('Unsupported jaw outline thickness')
        prim=asset.meshes[mesh]['primitives'][skin_slot]
        built,count=shell(asset,doc,binary,prim,position,outline_basis,tri,spec['registration'],jaw_mm/1000)
        primitives.append(built)
    out.mkdir(exist_ok=False)
    output=out/'avatar.glb'
    write_glb(output,doc,binary)
    saved=Asset(output)
    assert saved.nodes==asset.nodes and saved.doc['skins']==asset.doc['skins']
    assert saved.doc['extensions']==asset.doc['extensions'] and saved.buffers[0].startswith(asset.buffers[0])
    before = asset.meshes[mesh]['primitives']
    rebuilt = deepcopy(saved.meshes[mesh]['primitives'][:len(before)])
    rebuilt[skin_slot]['attributes']['POSITION'] = before[skin_slot]['attributes']['POSITION']
    assert rebuilt == before
    write(out/'build.json',{**base,'parent_sha256':g.sha(model),'model_sha256':g.sha(output),
        'visible_additions':[*base['visible_additions'],*([OUTLINE] if jaw_mm else [])],
        'brow_layers':brow_proof,'jaw_shell':{'width_mm':jaw_mm,'triangles':count}, 'chin':chin_proof,
        'brow_jaw_builder_sha256':g.sha(__file__),'human_review':'UNREVIEWED'})
    print('BUILT BROW AND JAW',brow_proof,jaw_mm,count)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','parent','decomposition','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--jaw-mm',type=float,default=1.35)
    cli.add_argument('--chin', choices=(0,1), type=int, default=0)
    main(**vars(cli.parse_args()))
