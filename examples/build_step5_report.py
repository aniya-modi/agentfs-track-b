import csv
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root=Path("data/results/step5_summary")
def read(name):
    with (root/name).open() as f: return list(csv.DictReader(f))
metrics=read("metrics.csv"); degree=read("degree_controls.csv")
topology=read("topology_controls.csv"); paired=read("paired_corrected.csv"); transfer=read("external_transfer.csv")
doc=Document()
sec=doc.sections[0]; sec.top_margin=sec.bottom_margin=Inches(.8); sec.left_margin=sec.right_margin=Inches(.85)
for style in ("Normal","Title","Heading 1","Heading 2","Caption"):
    st=doc.styles[style]; st.font.name="Times New Roman"; st.font.color.rgb=RGBColor.from_string("000000")
doc.styles["Normal"].font.size=Pt(12)
doc.styles["Normal"].paragraph_format.space_after=Pt(6)
doc.styles["Normal"].paragraph_format.line_spacing=1.1
doc.styles["Title"].font.size=Pt(19); doc.styles["Heading 1"].font.size=Pt(15)
doc.styles["Heading 2"].font.size=Pt(13)
footer=sec.footer.paragraphs[0]; footer.alignment=1
field=OxmlElement("w:fldSimple"); field.set(qn("w:instr"),"PAGE"); footer._p.append(field)
def para(s): doc.add_paragraph(s)
def heading(s): doc.add_heading(s,level=1)
def table(headers,rows):
    t=doc.add_table(rows=1,cols=len(headers)); t.style="Light Shading Accent 1"
    for c,h in zip(t.rows[0].cells,headers): c.text=h
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row in rows:
        cells=t.add_row().cells
        for c,v in zip(cells,row): c.text=str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(2)
                for r in p.runs: r.font.size=Pt(10)
def pct(x): return f"{100*float(x):.2f}%"
def num(x): return f"{float(x):.3f}"
doc.add_heading("Research Experiments",0)
para("Pathway-aware feature selection | Experimental results and interpretation")
para("Five public microarray cohorts were evaluated using matched within-cohort splits. This report separates predictive performance, pathway representation, stability and external transfer. Results are exploratory and do not establish clinical utility.")
heading("Protocol")
para("Each selector retains 50 probes. M4 and M6 variants use a fixed coverage coefficient of 0.5, square-root pathway-size weighting and max-initial normalization. Within each dataset, the same stratified five-fold splits are repeated three times with seed 42. Three inner folds select logistic-regression C from 0.1, 1 and 10. Imputation, selection and scaling are fitted within training folds. Balanced accuracy and macro-F1 are averaged across the 15 held-out folds.")
para("M4 rewards a pathway on its first hit. M6a uses logarithmic coverage, M6b capped-linear coverage with degree correction, and M6c logarithmic coverage with degree correction. Consult the selector implementation for exact definitions. The principal feature unit is a probe. Distinct-gene coverage excludes ambiguous mappings and counts each gene once per pathway.")
heading("1. Coverage design comparison")
para("Balanced accuracy and distinct-gene triple-hit coverage are shown below. C3 is the fraction of reachable pathways represented by at least three distinct, unambiguously mapped genes.")
table(["Dataset","Method","Bal. acc.","Gene C3"],[[r["dataset"],r["method"],pct(r["balanced_accuracy"]),pct(r["distinct_gene_c3"])] for r in metrics if r["method"] in ("m4","m6a","m6b","m6c")])
para("A higher coverage value describes representation in the chosen annotation snapshot. It does not establish pathway activity or a predictive improvement.")
heading("2. Baseline comparison")
table(["Dataset","Method","Bal. acc.","Macro-F1"],[[r["dataset"],r["method"],pct(r["balanced_accuracy"]),pct(r["macro_f1"])] for r in metrics if r["method"] not in ("m4","m6a","m6b","m6c")])
para("F-score is univariate ANOVA. mRMR uses mutual-information relevance and redundancy within a 100-feature candidate pool. LASSO ranks L1-logistic coefficients with C=1. Hypergraph centrality uses fold-local relevance propagation. These settings do not exhaust the baseline literature.")
doc.add_heading("Paired comparisons against F-score",2)
para("The corrected resampled t approximation accounts for overlapping train/test folds using the test-to-train ratio. Holm adjustment is applied within each dataset. These exploratory tests have limited power and do not treat the 15 folds as independent.")
table(["Dataset","Method","Δ bal. acc.","Holm p"],[[r["dataset"],r["method"],f'{100*float(r["mean_difference"]):+.2f} pp',num(r["holm_p_within_dataset"])] for r in paired])
heading("3. Degree-matched random panels")
para("For each saved panel, 200 random panels match its exact probe annotation-degree histogram. Sampling is without replacement within a panel, from the full universe, so selected probes may recur. C3 here counts probes, not distinct genes. The tail probabilities are descriptive per-fold conditional comparisons.")
table(["Dataset","Method","Observed C3","Null C3"],[[r["dataset"],r["method"],pct(r["observed_c3"]),pct(r["null_mean_c3"])] for r in degree])
heading("4. Degree-preserving topology controls")
para("Three independently seeded edge-swap runs preserve every probe degree and pathway size. M6b and M6c are refitted on each rewired incidence matrix. Coverage is scored against the original biological incidence matrix. Results below average over the three rewires. The swap process is a constrained null and is not guaranteed to sample uniformly.")
groups={}
for r in topology: groups.setdefault((r["dataset"],r["method"]),[]).append(r)
table(["Dataset","Method","Real BA","Rewired BA","Real C3","Rewired C3"],[[d,m,pct(v[0]["real_balanced_accuracy"]),pct(sum(float(x["rewired_balanced_accuracy"]) for x in v)/len(v)),pct(v[0]["real_c3"]),pct(sum(float(x["rewired_panel_original_c3"]) for x in v)/len(v))] for (d,m),v in groups.items()])
heading("5. Stability and redundancy")
para("Jaccard, Kuncheva and Nogueira summarize feature overlap across outer-fold panels. Mean absolute pairwise correlation is computed using training samples. The same samples contribute to multiple folds, so these are descriptive stability estimates.")
table(["Dataset","Method","Jaccard","Nogueira","Mean |r|"],[[r["dataset"],r["method"],num(r["jaccard"]),num(r["nogueira"]),num(r["mean_abs_correlation"])] for r in metrics])
heading("6. External cohort transfer")
para("GSE2034 and GSE2603 use the same GPL96 probe identifiers. Each direction fits and tunes on the training cohort only, then evaluates the other cohort. The binary bone-relapse and bone-metastasis labels are harmonized as related events. Follow-up and ascertainment can differ, and distinct accession IDs do not prove patient independence.")
table(["Train → test","Method","Bal. acc.","Macro-F1"],[[r["train"]+" → "+r["test"],r["method"],pct(r["balanced_accuracy"]),pct(r["macro_f1"])] for r in transfer])
heading("Scope and limitations")
para("Golub is the development reference. The other cohorts provide separate within-cohort evaluations. Previously examined datasets and settings make the analysis exploratory. Annotation coverage differs by platform, and pathway membership may be incomplete. Fixed settings were agreed in advance for this run but prior experiments informed their choice. External transfer is limited to the compatible breast cohorts. No agent ablation or clinical validation is established by these experiments.")
para("Detailed fold records and source hashes are stored in data/results/coverage_designs, research_baselines, research_controls and the external-transfer results folder. Summary tables accompany the saved results. The paired tests use an approximate variance correction and should be interpreted alongside effect sizes and confidence intervals.")
doc.save("reports/Research_Experiments.docx")
