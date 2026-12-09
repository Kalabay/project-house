import json
from pathlib import Path

import numpy as np
from PIL import ImageEnhance, ImageOps

from prepare import DATES, ROOT, read_snapshot

from vision import download, encode, encoder


def main():
    before, after = [read_snapshot(date) for date in DATES]
    chosen = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
    photos = [row["listing"]["image"] for row in chosen]
    photos += [before[row["listing"]["id"]]["image"] for row in chosen if row["listing"]["id"] in before]
    items = [(url, download(url)) for url in dict.fromkeys(photos)]
    items = [(url,img) for url,img in items if img is not None]
    imgs = [img for _,img in items]
    if not imgs:
        return
    sess = encoder()
    normal = encode(sess, imgs)
    transforms = {
        "crop": [img.crop((img.width//8,img.height//10,img.width*7//8,img.height*9//10)) for img in imgs],
        "brightness": [ImageEnhance.Brightness(img).enhance(.66) for img in imgs],
        "rotation": [img.rotate(12, expand=False) for img in imgs],
        "mirror": [ImageOps.mirror(img) for img in imgs]
    }
    output = {"images": len(imgs), "transforms": {
        key: {"median": round(float(np.median(np.sum(normal*encode(sess, alt),axis=1))),4)}
        for key,alt in transforms.items()}}
    lookup = dict(zip([url for url,_ in items],normal))
    output["real_examples"] = [
        {"id": row["listing"]["id"], "same_link": a == b, "cosine": round(float(np.clip(lookup[a]@lookup[b],-1,1)),4)}
        for row in chosen
        if row["listing"]["id"] in before
        for a,b in [(before[row["listing"]["id"]]["image"],row["listing"]["image"])]
        if a in lookup and b in lookup
    ]
    (ROOT / "photo-check.json").write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()