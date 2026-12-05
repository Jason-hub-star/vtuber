"""Check 07 brow and jaw against the approved crop and nine actual GLB poses."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build import g, load_pinned, read
from check_07_eyeliner import FONT, POSES
from render import write

HERE = Path(__file__).resolve().parent


def compare(run, previous, trace):
    spec = read(HERE/'07.json')
    proof = read(run/'render-lashes/render.json')
    source = Image.open(load_pinned(spec['source'])).convert('RGB')
    profile, reg = spec['render_camera'], spec['registration']
    faces = [Image.open(run/f'{item}/0:0/real.png').convert('RGB') for item in ('before','poses')]
    assert proof['camera']==profile and proof['source_sha256']==spec['source']['sha256']
    assert proof['model_sha256']==g.sha(run/'face-lashes/avatar.glb')
    assert proof['parent_sha256']==g.sha(previous/'face-lashes/avatar.glb')
    px = faces[0].height/profile['span']
    spacing = px*reg['scale']
    center = np.array(faces[0].size)/2 + px*(np.asarray(profile['center'])+reg['native_mid'])
    shift = center - spacing*np.asarray(reg['source_mid'])
    matrix = (spacing,0,shift[0],0,spacing,shift[1])

    fixed = [frame.transform(source.size,Image.Transform.AFFINE,matrix,Image.Resampling.BILINEAR) for frame in faces]
    rgb = [np.asarray(frame,dtype=np.int16) for frame in (source,*fixed)]
    # These narrow patches show ink and adjacent skin in the raw master.
    # The decomposition's hair alpha has a cutout for brow ownership and
    # cannot identify which brow pixels were visibly in front of the bangs.
    brow = {}
    for side, (x0,y0,x1,y1) in {'left':(544,316,557,331),'right':(684,309,714,333)}.items():
        roi = np.s_[y0:y1,x0:x1]
        brow[side] = [round(float(np.abs(frame[roi]-rgb[0][roi]).mean()),3) for frame in rgb[1:]]
        assert brow[side][1] < brow[side][0], f'{side} source color mismatch increased'

    face_source = Image.open(load_pinned(read(trace)['face_layer'])).convert('RGBA').resize(source.size).getchannel('A')
    projected = [np.asarray(Image.open(run/f'{item}/0:0/skin.png').convert('L')
                 .transform(source.size,Image.Transform.AFFINE,matrix,Image.Resampling.BILINEAR))>=128 for item in ('before','poses')]
    slices = np.arange(625,651)
    masks = [np.asarray(face_source)>=128, *projected]
    bottom = [np.array([np.flatnonzero(mask[540:606,x]).max()+540 for x in slices]) for mask in masks]
    chin = [round(float(np.abs(x-bottom[0]).mean()),3) for x in bottom[1:]]
    assert chin[1] < chin[0], 'Chin in actual rendered skin is farther from the original'
    # An exterior stroke must not reach well inside the baseline skin in any view.
    line = {}
    for yaw,pitch in POSES:
        key = f'{yaw}:{pitch}'
        old = np.asarray(Image.open(previous/f'poses/{key}/skin.png').convert('L')) >= 128
        mask = np.asarray(Image.open(run/f'poses/{key}/jaw.png').convert('L')) >= 128
        inside = cv2.erode(old.astype('uint8'),np.ones((7,7),np.uint8)) != 0
        line[key] = {'outline_px': int(mask.sum()),'deep_inside_skin_px':int((inside & mask).sum())}
        assert line[key]['outline_px'] > 100 and not line[key]['deep_inside_skin_px'], key

    motions = proof['transitions']
    a = {row['yaw']:row for row in motions if row['model']=='parent'}
    b = {row['yaw']:row for row in motions if row['model']=='candidate'}
    assert set(a)==set(b)=={-25,-15,0,15,25}
    for angle in b:
        assert a[angle]['iris_pixels']==b[angle]['iris_pixels']
        assert a[angle]['closed_half_open_pixels']==b[angle]['closed_half_open_pixels']
        assert b[angle]['return_exact'] and b[angle]['blink_transitions_pass']

    font = ImageFont.truetype(FONT,22)
    board = Image.new('RGB',(1242,625),'#28232a')
    pen = ImageDraw.Draw(board)
    for i,(name,image) in enumerate(zip(('승인 원화','이전 07','눈썹·턱선 수정'),(source,*fixed),strict=True)):
        x=i*414+8
        pen.text((x,7),name,fill='white',font=font)
        for box,size,y in (((433,306,833,610),(400,304),39),
                           ((465,300,803,351),(400,60),365),
                           ((526,525,735,601),(400,146),452)):
            board.paste(image.crop(box).resize(size,Image.Resampling.LANCZOS),(x,y))
    board.save(run/'brow-jaw-comparison.png')

    wan = read(run/'wan-pose-references.json')
    grid = Image.new('RGB',(990,1176),'#28232a')
    pen = ImageDraw.Draw(grid)
    for i,(a,b) in enumerate(POSES):
        x,y = 330*(i%3),392*(i//3)
        key = f'{a}:{b}'
        pen.text((x+8,y+3),f'{a:+}° / {b:+}°   07',fill='white',font=font)
        image = Image.open(run/f'poses/{key}/real.png').convert('RGB')
        grid.paste(image.crop((390,291,825,611)).resize((316,232),Image.Resampling.LANCZOS),(x+7,y+28))
        pen.text((x+9,y+266),'Wan 참고',fill='white',font=font)
        image = Image.open(load_pinned(wan[key])).convert('RGB')
        grid.paste(image.crop((233,153,483,312)).resize((165,105),Image.Resampling.LANCZOS),(x+83,y+289))
    grid.save(run/'nine-pose-brow-jaw.png')

    out = {'status':'PASS_BROW_JAW_SCREEN_TEST','model_sha256':proof['model_sha256'],'parent_sha256':proof['parent_sha256'],
           'source_sha256':spec['source']['sha256'],'visible_brow_RGB_error_before_after':brow,
           'chin_bottom_error_before_after_source_px':chin,'jaw_visibility_by_pose':line,
           'eye_mouth_transition_counts_unchanged':True,'human_review':'PENDING'}
    write(run/'brow-jaw-check.json',out)
    print(out)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','previous','trace'):
        parser.add_argument('--'+name,type=Path,required=True)
    compare(**vars(parser.parse_args()))
