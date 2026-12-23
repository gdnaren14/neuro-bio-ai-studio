"""Manifest provenance, connected leakage groups, frozen split and handoff."""
import hashlib,io,json,zipfile,csv
from dataclasses import dataclass
import numpy as np
from studio.data import Dataset
from studio.cloud import validate_dataset
from studio.dataset_lab import split_three
from .schema import manifest,json_obj,read_zip,fail
from .adapters import metadata,convert
def digest(b):return hashlib.sha256(b).hexdigest()
def hash_row(x):
    a=np.asarray(x,dtype="<f4").copy(); a[a==0]=0
    return digest(a.tobytes())
def connected_groups(rows,x):
    roots=list(range(len(rows)))
    def find(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]];i=roots[i]
        return i
    def union(i,j):
        a,b=find(i),find(j);roots[max(a,b)]=min(a,b)
    seen={}; dup={}; duplicates=0
    for i,r in enumerate(rows):
        for k in ("experiment","donor","batch"):
            if r[k]:
                token=(k,r[k])
                if token in seen:union(i,seen[token])
                else:seen[token]=i
        h=hash_row(x[i])
        if h in dup:
            j=dup[h]
            if rows[j]["label"]!=r["label"]:fail("Identical measurements have conflicting labels")
            union(i,j);duplicates+=1
        else:dup[h]=i
    return np.array([f"component-{find(i):04d}" for i in range(len(rows))]),duplicates
@dataclass
class Prepared:
    dataset:Dataset
    manifest:dict
    rows:list
    masks:dict
    audit:dict
    split_rows:list
def prepare(blob,approved=False,seed=42):
    if type(seed)!=int or not 0<=seed<=100000:fail("Invalid split seed")
    files=read_zip(blob);m=manifest(json_obj(files["manifest.json"]),approved)
    rows=metadata(files);x,masks=convert(files,m,rows)
    groups,dups=connected_groups(rows,x)
    if len(set(groups))<5:fail("Fewer than five independent components after grouping; expand independent experiments")
    d=validate_dataset(Dataset(x,np.array([r["label"] for r in rows]),groups,
        f"{m['origin']} | {m['organ']} | {m['accession']} | manifest SHA256 {digest(json.dumps(m,sort_keys=True).encode())} | user-declared provenance"))
    tr,va,te=split_three(d,seed)
    split_rows=[]; sets=[]
    for label,ix in zip(("train","validation","test"),(tr,va,te)):
        sets.append(set(groups[ix]))
        for i in ix:split_rows.append(dict(sample_id=rows[i]["sample_id"],label=str(d.y[i]),group=str(groups[i]),split=label,row=int(i)))
    overlap=sum(len(sets[i]&sets[j]) for i in range(3) for j in range(i))
    if overlap:fail("Group leakage")
    audit=dict(organ=m["organ"],origin=m["origin"],source_id=m["source_id"],adapter=m["adapter"],
        source_sha256=digest(blob),dataset_sha256=digest(d.to_npz()),samples=len(rows),shape=list(d.x.shape),
        groups=len(set(groups)),exact_duplicate_rows=dups,mask_count=len(masks),group_overlap=overlap,seed=seed,
        partitions={k:{"rows":len(ix),"groups":len(set(groups[ix])),"labels":dict(zip(*[a.tolist() for a in np.unique(d.y[ix],return_counts=True)]))}
                    for k,ix in zip(("train","validation","test"),(tr,va,te))},
        limitations="Exact duplicate and declared group checks only; no near-duplicate detection, independent source verification or biological validity.")
    return Prepared(d,m,rows,masks,audit,sorted(split_rows,key=lambda r:r["row"]))
def csv_bytes(rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return s.getvalue().encode()
def handoff(p):
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("dataset.npz",p.dataset.to_npz());z.writestr("manifest.json",json.dumps(p.manifest,indent=2))
        z.writestr("audit.json",json.dumps(p.audit,indent=2));z.writestr("split.csv",csv_bytes(p.split_rows))
        z.writestr("samples.csv",csv_bytes(p.rows))
        if p.masks:
            out=io.BytesIO();np.savez_compressed(out,**p.masks);z.writestr("masks.npz",out.getvalue())
        z.writestr("README.txt","Prepared classification features; masks are separate, not trained. Split seed in audit.json. No biological validation. Preserve manifest and split; do not use unrelated data as coupled measurements.")
    return b.getvalue()
