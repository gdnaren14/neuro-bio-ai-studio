"""Bounded manifest and ZIP reader; no extraction or network access."""
import csv,io,json,re,zipfile
from urllib.parse import urlsplit
from studio.cloud import MAX_UPLOAD,MAX_EXPANDED,memory_check
from bio.catalog import get,SOURCES
from .sources import PROFILES
ADAPTERS={"image":"image_png","signal":"trace_csv","coupled":"trace_csv","assay":"table_csv","physical":"table_csv","omics":"counts_csv"}
KEYS={"schema","organ","origin","source_id","source_url","accession","license","adapter","features","units","label_definition","grouping","window","sample_hz","image_shape"}
def fail(msg): raise ValueError(msg)
def identifier(v):
    if not isinstance(v,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",v): fail("Use bounded nonidentifying IDs")
    return v
def json_obj(blob):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out: fail("Duplicate JSON key")
            out[k]=v
        return out
    try:return json.loads(blob,object_pairs_hook=pairs,parse_constant=lambda _:fail("Nonfinite JSON"))
    except (UnicodeError,RecursionError) as e: raise ValueError("Invalid JSON") from e
def manifest(m,approved=False):
    if not isinstance(m,dict) or set(m)!=KEYS or m["schema"]!="NSTBIO-B1":fail("Invalid manifest schema/keys")
    organ=get(m["organ"]); adapter=ADAPTERS[organ["modality"]]
    if m["adapter"]!=adapter:fail("Adapter does not match organ modality")
    if m["origin"] not in ("synthetic","public recorded"):fail("Invalid origin")
    for k in ("accession","license","label_definition","grouping"):
        if not isinstance(m[k],str) or not m[k].strip() or len(m[k])>512:fail("Missing or excessive "+k)
    if m["origin"]=="public recorded":
        if not approved or m["source_id"] not in SOURCES or m["source_id"]=="D13":fail("Confirm authorized public data and a dataset source, not a project registry")
        if organ["modality"] not in PROFILES[m["source_id"]][0].split(","):fail("Source profile does not match the selected modality; find matching recorded data")
        if not isinstance(m["source_url"],str) or len(m["source_url"])>512:fail("Invalid source URL")
        u=urlsplit(m["source_url"])
        if u.scheme!="https" or not u.hostname or u.username or u.password:fail("Require public HTTPS provenance URL")
    elif m["source_id"]!="SYNTHETIC" or m["source_url"]!="":fail("Synthetic fixture must be explicitly labeled")
    f=m["features"]; units=m["units"]
    if not isinstance(f,list) or not isinstance(units,list) or len(f)!=len(units) or not 1<=len(f)<=1024:fail("Feature/unit mismatch")
    for k in f: identifier(k)
    if len(set(f))!=len(f) or set(f)&{"sample_id","time_s"}:fail("Invalid or duplicate feature names")
    if any(not isinstance(u,str) or not u.strip() or len(u)>64 for u in units):fail("Units required")
    if adapter=="image_png":
        sh=m["image_shape"]
        if not isinstance(sh,list) or len(sh)!=2 or any(type(v)!=int or v<1 or v>32 for v in sh) or f!=["intensity"]:fail("Image requires named intensity and shape up to 32 x 32")
    elif m["image_shape"] is not None:fail("Unexpected image shape")
    if adapter=="trace_csv":
        w=m["window"]; hz=m["sample_hz"]
        if type(w)!=int or not 2<=w<=256 or w*len(f)>1024 or type(hz) not in (int,float) or not 0<hz<=100000:fail("Invalid trace window/rate")
        if organ["modality"]=="coupled" and len(f)<2:fail("Coupled data needs synchronized channels")
    elif m["window"] is not None or m["sample_hz"] is not None:fail("Unexpected trace parameters")
    return m
def read_zip(blob):
    memory_check()
    if not isinstance(blob,bytes) or not 0<len(blob)<=MAX_UPLOAD:fail("ZIP exceeds 8 MiB")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        infos=z.infolist()
        if not 3<=len(infos)<=2403 or sum(i.file_size for i in infos)>MAX_EXPANDED:fail("ZIP entry/expanded size limit")
        names=[i.filename for i in infos]
        if len(set(names))!=len(names):fail("Duplicate archive entry")
        for i in infos:
            if i.flag_bits&1 or i.is_dir() or not re.fullmatch(r"(manifest\.json|samples\.csv|values\.csv|(?:images|masks)/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\.png)",i.filename):
                fail("Unexpected archive path or encrypted entry")
        if not {"manifest.json","samples.csv"}<=set(names):fail("Missing manifest or samples")
        if z.getinfo("manifest.json").file_size>32768:fail("Manifest too large")
        return {n:z.read(n) for n in names}
def read_csv(blob,header,maxrows):
    rd=csv.reader(io.StringIO(blob.decode("utf-8-sig")),strict=True)
    if next(rd,None)!=header:fail("CSV header mismatch; expected "+",".join(header))
    out=[]
    for row in rd:
        if len(out)>=maxrows or len(row)!=len(header) or any(len(v)>128 for v in row):fail("CSV row/field limit or malformed row")
        out.append(dict(zip(header,row)))
    if not out:fail("CSV empty")
    return out
