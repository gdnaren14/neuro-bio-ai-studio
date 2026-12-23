"""Dataset discovery/export guidance, not live download clients."""
from bio.catalog import SOURCES
PROFILES={
"D01":("image,signal,assay,omics,physical,coupled","Select authorized matching MPS export and map labels, units, experiment metadata; access may be restricted"),
"D02":("image","Extract labeled quality image records as grayscale crops; quality labels only; do not invent organ-specific endpoints"),
"D03":("image","Select authorized biological microscopy records, annotate labels/masks; retain experiment grouping"),
"D04":("omics","Export an integer gene-count subset and existing cell labels; retain donor IDs"),
"D05":("omics","Select GEO records with raw nonnegative integer counts and existing labels; no normalized/log expression as counts"),
"D06":("omics","Select authorized gene-count subset and cell labels; retain donor grouping"),
"D07":("image,omics","Export matching tissue image crops or count matrix; labels and donor groups required"),
"D08":("signal,coupled","Export fixed synchronized recorded windows and existing labels; retain recording ID; no invented coupling"),
"D09":("assay,omics","Export matching numeric assays or raw counts, experimental labels and groups; access and data semantics must be checked"),
"D10":("signal","Export authorized public matched physiological waveform windows and recording groups; proxy, not chip evidence"),
"D11":("omics","Retina organoid gene counts; only omics, NOT microscopy or retinal waveforms"),
"D12":("omics","Inner-ear organoid gene counts; only omics, NOT hair-cell waveforms"),
"D13":("","Project discovery only; not accepted as data provenance"),
"D14":("image","Export matching authorized microscopy crops, masks and group metadata"),
"D15":("assay","Chemical assay reference only; no claim of tissue response; verify matched endpoint and labels")}
def profiles():
    return [dict(source_id=k,name=SOURCES[k][0],url=SOURCES[k][1],scope=SOURCES[k][2],
        compatible_modalities=mode,local_conversion=guide,verification="Normalized fixture tested; native provider export/access not verified")
        for k,(mode,guide) in PROFILES.items()]
