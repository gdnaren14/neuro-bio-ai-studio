"""Research recommendations, not verified tissue-specific models or dataset matches."""
import csv,io
from pathlib import Path
from studio.organ_catalog import ROWS
SOURCES={
"D01":("MPS-Db / EveAnalytics","https://www.pitt-trace.pitt.edu/eveanalytics/","MPS platform information; access and public dataset availability must be checked"),
"D02":("OoC quality images","https://zenodo.org/records/10203721","Direct OoC images: quality labels; not all 100 targets"),
"D03":("BioImage Archive","https://www.ebi.ac.uk/bioimage-archive/","Microscopy repository; tissue match and labels must be checked"),
"D04":("Human Cell Atlas","https://data.humancellatlas.org/","Cell atlas proxy; not chip measurements"),
"D05":("GEO","https://www.ncbi.nlm.nih.gov/geo/","Expression repository; tissue/assay proxy"),
"D06":("CELLxGENE","https://cellxgene.cziscience.com/","Single-cell atlas proxy"),
"D07":("HuBMAP","https://portal.hubmapconsortium.org/","Spatial tissue reference proxy"),
"D08":("DANDI","https://dandiarchive.org/","Recorded neurophysiology; not necessarily tissue-chip recordings"),
"D09":("LINCS","https://clue.io/lincs","Perturbation data proxy; check access"),
"D10":("PhysioNet","https://physionet.org/","Authorized public physiological recordings only; proxy"),
"D11":("Retinal organoid GEO","https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235582","Retinal organoid scRNA-seq reference; not images or recordings of chip activity"),
"D12":("Inner ear organoid GEO","https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE214099","Inner-ear organoid scRNA/snRNA-seq reference; not hair-cell activity recordings"),
"D13":("NIH tissue-chip projects","https://ncats.nih.gov/research/research-activities/tissue-chip/projects","Project registry, NOT a dataset"),
"D14":("Image Data Resource","https://idr.openmicroscopy.org/","Image repository; verify tissue match"),
"D15":("PubChem","https://pubchem.ncbi.nlm.nih.gov/","Chemical assay reference, not organ-chip data")}
WORKFLOWS={
"image":("W01","Microscope/image reader","crop and normalize using training data; annotate masks or classes","Dice/IoU for segmentation; macro F1 for classification"),
"signal":("W02","Recorded electrode, motion or optical sensor","window recordings and preserve recording groups; normalize on train","Macro F1 or MAE for continuous outcomes"),
"assay":("W03","Recorded assay, chemical or barrier measurements","validate units, missingness, batch and endpoint; scale train only","MAE/RMSE for regression; macro F1 for classification"),
"omics":("W04","Recorded sequencing and cell annotation","quality control, normalize counts and identify genes on train only","Held-out donor macro F1; inspect batch effects"),
"physical":("W05","Recorded geometry/force/flow sensor data","align geometry and boundary conditions; validate units and conservation","MAE/RMSE and physical residual on unseen conditions"),
"coupled":("W06","Synchronized multi-channel recordings","align timestamps and preserve whole coupled experiment; no unrelated dataset merging","Per-organ MAE/RMSE or F1; check coupling and calibration")}
def catalog():
    result=[]
    for base,line in zip(ROWS,Path(__file__).with_name("recommendations.psv").read_text(encoding="utf-8").splitlines(),strict=True):
        i,mode,endpoint,data,alg,ids=line.split("|")
        assert base["id"]=="OOC"+i
        code,sensor,prep,metric=WORKFLOWS[mode]
        result.append(dict(id=base["id"],target=base["target"],category=base["category"],modality=mode,
            research_endpoint=endpoint,ai_required="No; optional external analysis",candidate_algorithms=alg,required_recorded_data=data,
            source_ids=ids,source_urls="; ".join(SOURCES[k][1] for k in ids.split(",")),
            source_scope="Search leads/proxies; exact labeled chip dataset not established",sensor=sensor,workflow=code,preprocessing=prep,
            real_evaluation=metric,status="Research target; synthetic baseline only"))
    return result
def get(oid):
    return next((r for r in catalog() if r["id"]==oid),None) or (_ for _ in ()).throw(ValueError("Unknown organ ID"))
def csv_bytes(rows):
    b=io.StringIO(); w=csv.DictWriter(b,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); return b.getvalue().encode("utf-8-sig")
def workflow(oid):
    r=get(oid)
    return [f"Define research endpoint: {r['research_endpoint']}. AI is optional.",
        f"Find authorized recorded measurements: {r['required_recorded_data']}. Confirm labels, license and matching chip.",
        f"Prepare: {r['preprocessing']}. Tag chip/donor/experiment/batch groups.",
        "Freeze disjoint train, validation and test groups; fit preprocessing on train only.",
        f"Candidate research algorithms (not implemented here): {r['candidate_algorithms']}. Start with Linear/MLP demo.",
        f"Real-data evaluation plan: {r['real_evaluation']}. Validate separately on independent recorded experiments.",
        "Export baseline parameters and golden vectors for electronic inference only; no biological control or clinical use."]
