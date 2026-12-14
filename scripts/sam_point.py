"""Make an RGB/point observation request in the trained input format, without any reference mask."""
from pathlib import Path
import json,sys
from hashlib import sha256
from PIL import Image,ImageOps


def request(photo,x,y,dest):
    im=ImageOps.exif_transpose(Image.open(photo)).convert('RGB')
    w,h=im.size
    assert w*3==h*4,'this experiment uses a 4:3 full frame; crop the photo before choosing the coordinates'
    assert 0<=x<w and 0<=y<h and not dest.exists()
    xy=[int((x+.5)*640/w),int((y+.5)*480/h)]
    assert 0<=xy[0]<640 and 0<=xy[1]<480
    dest.mkdir()
    image=dest/'point.png'
    im.resize((640,480),Image.Resampling.LANCZOS).save(image)
    data=[dict(file=image.name,xy=xy,sha256=sha256(image.read_bytes()).hexdigest())]
    with (dest/'clicks.json').open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2)
    print(photo,(w,h),'->',image,xy)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5,'sam_point.py PHOTO X Y NEW_REQUEST_DIR'
    request(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
