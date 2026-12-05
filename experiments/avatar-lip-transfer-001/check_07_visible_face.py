"""Build a fixed-camera face comparison and detect protected-region regressions."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build import g, load_pinned, read
from check_07_eyeliner import FONT, POSES
from render import write

HERE = Path(__file__).resolve().parent


def main(run):
    spec = read(HERE/'07.json')
    source = Image.open(load_pinned(spec['source'])).convert('RGB')
    render = run/'render-lashes'
    proof = read(render/'render.json')
    before, after = [Image.open(render/side/'+0_review.png').convert('RGB') for side in ('parent', 'candidate')]
    camera, reg = proof['camera'], spec['registration']
    assert before.size == after.size == (1200, 1280)
    assert proof['status'] == 'PASS_RENDER_TRANSITIONS' and proof['source_sha256'] == spec['source']['sha256']
    assert proof['model_sha256'] == g.sha(run/'face-lashes/avatar.glb')
    px = before.height / camera['span']
    sc = px*reg['scale']
    center = np.array([before.width/2, before.height/2]) + px*(np.asarray(camera['center'])+reg['native_mid'])
    offset = center - sc*np.asarray(reg['source_mid'])
    transform = (sc, 0, offset[0], 0, sc, offset[1])
    before, after = [image.transform(source.size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)
                     for image in (before, after)]
    box = (597, 501, 680, 526)
    target = np.array(source.crop(box), dtype=np.int16)
    residual = [round(float(np.abs(np.array(im.crop(box), dtype=np.int16)-target).mean()), 3) for im in (before, after)]
    assert residual[1] < residual[0], 'The registered lip color did not approach the original'
    for bounds in ((455, 350, 813, 420), (604, 447, 655, 493)):
        assert before.crop(bounds).tobytes() == after.crop(bounds).tobytes(), 'Protected eye or nose area changed'
    mask = np.array(Image.open(run/'face-lashes/cheek-repair-source-mask.png').convert('L')) >= 200
    side_noise = {}
    for side, bounds in (('left', (487,430,540,488)), ('right', (729,464,766,489))):
        x0,y0,x1,y1 = bounds
        values = []
        for im in (before, after):
            channel = np.array(im, dtype=np.float32)[..., 1]
            noise = np.abs(channel - cv2.GaussianBlur(channel, (0,0), 2.2))
            values.append(round(float(noise[y0:y1,x0:x1][mask[y0:y1,x0:x1]].mean()), 3))
        assert 0 < values[1] < values[0], 'A cheek residue became sharper'
        side_noise[side] = values
    font = ImageFont.truetype(FONT, 24)
    fronts = (source, before, after)
    sheet = Image.new('RGB', (1070, 395), '#28232a')
    pen = ImageDraw.Draw(sheet)
    for i, (name, view) in enumerate(zip(('승인 원화', '이전 07', '입선·볼 수정'), fronts, strict=True)):
        x = i*356+8
        pen.text((x, 7), name, font=font, fill='#fff5ef')
        sheet.paste(view.crop((485, 381, 768, 594)).resize((344, 259), Image.Resampling.LANCZOS), (x, 40))
        sheet.paste(view.crop(box).resize((334, 95), Image.Resampling.LANCZOS), (x+5, 300))
    sheet.save(run/'face-ab-comparison.png')

    sheet = Image.new('RGB', (3*325, 3*226), '#28232a')
    pen = ImageDraw.Draw(sheet)
    for i, (yaw, pitch) in enumerate(POSES):
        x, y = i%3*325, i//3*226
        face = Image.open(run/f'poses/{yaw}:{pitch}/real.png').convert('RGB')
        tile = face.crop((401, 342, 819, 597)).resize((311, 190), Image.Resampling.LANCZOS)
        pen.text((x+7,y+4),f'{yaw:+}° / {pitch:+}°',font=font,fill='#fff5ef')
        sheet.paste(tile,(x+7,y+32))
    sheet.save(run/'face-nine-views.png')

    sheet = Image.new('RGB', (4*258, 250), '#28232a')
    pen = ImageDraw.Draw(sheet)
    for i, (state, title) in enumerate((('closed','기본 미소'),('half','반개구'),('open','입 벌림'),('return','복귀'))):
        x = i*258+7
        pen.text((x, 2),title,font=font,fill='#fff5ef')
        for j, (side, caption) in enumerate((('parent','이전'),('candidate','수정'))):
            y = j*106+34
            face = Image.open(render/side/f'+0_{state}.png').convert('RGB')
            tile = face.crop((220,224,394,295)).resize((242,99), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x,y))
            pen.rectangle((x+3,y+3,x+58,y+29),fill='#28232a')
            pen.text((x+6,y+1),caption,font=font,fill='#fff5ef')
    sheet.save(run/'mouth-motion-review.png')
    record = {'status':'PASS_VISIBLE_FACE_LOCAL_CHANGE', 'model_sha256':proof['model_sha256'],
              'source_sha256':spec['source']['sha256'], 'parent_sha256':proof['parent_sha256'],
              'lip_rgb_error_mean_before_after':residual,
              'cheek_local_high_frequency_before_after':side_noise, 'protected_eyes_and_nose_pixels_exact':True,
              'scope':'Local face screens; estimated cheek behind hair', 'human_review':'PENDING'}
    write(run/'appearance-check.json',record)
    print(record)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    main(cli.parse_args().run)
