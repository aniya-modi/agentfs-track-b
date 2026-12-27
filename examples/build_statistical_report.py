from docx import Document
from docx.shared import Pt,RGBColor, Inches
from pathlib import Path
import json,csv
root=Path('data/results/statistical_analysis')
s=json.loads((root/'summary.json').read_text())
def read(n): return list(csv.DictReader((root/n).open()))
d=Document()
for st in d.styles:
 if st.type in (1,2):
  st.font.name='Times New Roman'; st.font.color.rgb=RGBColor(0,0,0)
d.styles['Normal'].font.size=Pt(12)
d.add_heading('Statistical Analysis',0)
d.add_paragraph('Matched evaluations on five microarray cohorts. Results are exploratory and do not establish clinical validity.')
d.add_heading('Paired comparisons',1)
d.add_paragraph('Each method is compared with F-score on the same 15 outer splits. The Nadeau–Bengio approximation uses variance (1/N + n_test/n_train) × s² of paired differences, with N = 15 and 14 degrees of freedom. Intervals are approximate 95% intervals. Holm adjustment is applied within each dataset. Overlapping folds share samples.')
t=d.add_table(rows=0,cols=5); t.style='Table Grid'
def row(t,vals):
 for c,v in zip(t.add_row().cells,vals): c.text=str(v)
row(t,['Dataset','Method','Δ BA (pp)','95% CI (pp)','Holm p'])
for r in read('paired_corrected.csv'):
 row(t,[r['dataset'],r['method'],f"{100*float(r['mean_difference']):+.2f}",f"{100*float(r['corrected_ci_low']):+.2f} to {100*float(r['corrected_ci_high']):+.2f}",f"{float(r['holm_p_within_dataset']):.3f}"])
d.add_heading('Across-cohort exploratory analysis',1)
d.add_paragraph(f"Friedman statistic {s['friedman_statistic']:.3f}, asymptotic p = {s['friedman_asymptotic_p']:.3f}. A 100,000-draw within-cohort permutation check gives p = {s['permutation_p']:.3f}. The five cohorts differ in endpoint and platform and the two breast cohorts may be related. This pooled rank analysis is descriptive, not a confirmatory test across independent comparable tasks.")
d.add_paragraph('Pairwise Wilcoxon signed-rank tests with Holm adjustment across all 28 pairs are provided in across_cohort_posthoc.csv. With five blocks, power and attainable p-value resolution are limited. No broad superiority claim follows from these tests.')
d.add_heading('Degree-matched controls',1)
d.add_paragraph('Each selected panel is compared with 200 random panels matching its probe annotation-degree histogram. The full universe is sampled without replacement within each panel. Mean fold tail probabilities are descriptive and are not pooled significance tests. C1–C3 count probe memberships.')
t=d.add_table(rows=0,cols=4); t.style='Table Grid'; row(t,['Dataset','Method','Observed C3','Null C3'])
for r in read('degree_controls.csv'):
 if r['method'] in ('m6b','m6c'):
  row(t,[r['dataset'],r['method'],f"{100*float(r['observed_c3']):.2f}%",f"{100*float(r['null_mean_c3']):.2f}%"])
d.add_heading('Topology controls',1)
d.add_paragraph('Three seeded degree-preserving rewires retain probe degrees and pathway sizes. Coverage is evaluated on the original incidence matrix. Three rewires provide limited evidence about the null distribution. Per-seed results are in topology_controls.csv.')
d.add_heading('Interpretation',1)
d.add_paragraph('Report effect sizes and intervals per dataset. More independent cohorts with harmonized endpoints and additional rewires would strengthen inference. The full tables and reproducible script are in data/results/statistical_analysis and examples/statistical_analysis.py.')
d.save('reports/Statistical_Analysis.docx')
