"""Convert explicit normalized exports; not native archive-specific API clients."""
import io, numpy as np
from decimal import Decimal, InvalidOperation
from PIL import Image
from .schema import read_csv,identifier,fail
META=["sample_id","label","experiment","donor","batch"]
def metadata(files):
    rows=read_csv(files["samples.csv"],META,1200)
    for r in rows:
        for key in META:
            if key in ("donor","batch") and r[key]=="":continue
            identifier(r[key])
    if len({r["sample_id"] for r in rows})!=len(rows):fail("Duplicate sample ID")
    return rows
def numeric(row,features):
    try:x=np.asarray([float(row[k]) for k in features],dtype=np.float32)
    except (ValueError,OverflowError):fail("Nonnumeric measurement")
    if not np.isfinite(x).all() or np.max(np.abs(x))>1e12:fail("Nonfinite/out-of-range measurement")
    return x
def png(blob,shape,mask=False):
    with Image.open(io.BytesIO(blob),formats=["PNG"]) as im:
        if im.size!=(shape[1],shape[0]) or im.mode!="L" or getattr(im,"n_frames",1)!=1:fail("Expected single grayscale PNG of declared shape")
        a=np.asarray(im,dtype=np.uint8)
    if mask and not np.isin(a,[0,255]).all():fail("Mask must contain only 0/255")
    return a
def convert(files,m,rows):
    ids=[r["sample_id"] for r in rows]; f=m["features"]; adapter=m["adapter"]
    expected={"manifest.json","samples.csv"}; masks={}
    if adapter=="image_png":
        xs=[]
        for sid in ids:
            p="images/"+sid+".png"; expected.add(p)
            if p not in files:fail("Missing image "+sid)
            xs.append(png(files[p],m["image_shape"])[None]/255.)
            p="masks/"+sid+".png"
            if p in files: expected.add(p); masks[sid]=png(files[p],m["image_shape"],True)//255
        x=np.stack(xs)
    elif adapter=="trace_csv":
        expected.add("values.csv")
        if "values.csv" not in files:fail("Missing values CSV")
        records=read_csv(files["values.csv"],["sample_id","time_s",*f],len(ids)*m["window"])
        bins={sid:[] for sid in ids}
        for r in records:
            if r["sample_id"] not in bins:fail("Unknown trace ID")
            bins[r["sample_id"]].append((float(r["time_s"]),numeric(r,f)))
        xs=[]
        for sid in ids:
            b=bins[sid]; t=np.asarray([v[0] for v in b])
            if len(b)!=m["window"] or not np.isfinite(t).all() or not np.allclose(t-t[0],np.arange(len(t))/m["sample_hz"],rtol=1e-5,atol=1e-8):fail("Misaligned or incomplete trace "+sid)
            xs.append(np.stack([v[1] for v in b]).T)
        x=np.stack(xs)
    else:
        expected.add("values.csv")
        if "values.csv" not in files:fail("Missing values CSV")
        records=read_csv(files["values.csv"],["sample_id",*f],len(ids))
        by={}
        for r in records:
            sid=r["sample_id"]
            if sid in by or sid not in ids:fail("Duplicate or unknown measurement ID")
            a=numeric(r,f)
            if adapter=="counts_csv":
                try:
                    counts=[Decimal(r[k]) for k in f]
                    if any(not v.is_finite() or v<0 or v>2**24 or v!=v.to_integral_value() for v in counts):fail("Omics requires exact nonnegative integer counts <= 2^24")
                except InvalidOperation:fail("Invalid count")
            by[sid]=a
        if set(by)!=set(ids):fail("Missing measurements")
        x=np.stack([by[sid] for sid in ids])
    if set(files)!=expected:fail("Unexpected or orphan archive members")
    return np.asarray(x,dtype=np.float32),masks
