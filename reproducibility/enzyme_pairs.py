"""Gene expression versus measured and predicted abundance for every direct enzyme-metabolite pair (Section 3.2,
Figure 2B-D and Supplementary Table S1), recomputed from the five-fold predictions of the main model.

A pair is a gene in the gene rule of a reaction adjacent to a metabolite node. Abundances are the out-of-fold predictions
in experiments/multihop_main. Pairs need at least ten samples with a measured abundance and variable expression and
abundance. Per metabolite, the median is taken over its enzyme genes; per pathway, over its metabolites.

Run: python reproducibility/enzyme_pairs.py --output DIR   (verify.py compares the result with manuscript_data/)
"""
from pathlib import Path
import argparse,json,re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'experiments/multihop_main';DATA=ROOT/'manuscript_data'
# Pairs named in Section 3.2, and the two shown sample by sample in Figure 2C and D.
NAMED=[('NNMT','1-methylnicotinamide'),('PFKP','fructose 1,6-diphosphate/glucose 1,6-diphosphate/myo-inositol diphosphates'),
       ('PDXK','pyridoxamine phosphate'),('GATM','guanidinoacetate')]
EXAMPLES=[('NNMT','1-methylnicotinamide'),('GATM','guanidinoacetate')]

def compute():
 import torch
 oof=np.load(RUN/'summary/out_of_fold_predictions.npz');rna=np.load(RUN/'inputs/rna.npz')
 assert np.array_equal(oof['sample_ids'],rna['sample_ids'])
 predicted,measured,features,nodes,groups=oof['predictions'],oof['targets'],oof['features'],oof['nodes'],oof['groups']
 expression,symbols=rna['rna'],rna['genes']
 column=json.loads((RUN/'inputs/gene_mapping.json').read_text())['gene_to_index']
 graph=torch.load(RUN/'inputs/graph.pt',map_location='cpu',weights_only=False)
 source,target=graph.edge_index.numpy();rows=[]
 for j,(feature,node) in enumerate(zip(features,nodes)):
  y=measured[:,j];observed=np.isfinite(y)
  if observed.sum()<10 or np.ptp(y[observed])==0:continue
  reactions=set(target[source==node])|set(source[target==node])
  genes={g for n in reactions for g in re.findall(r'ENSG\d+',str(graph.gene_rules[n] or '')) if g in column}
  for gene in sorted(genes):
   x=expression[:,column[gene]];ok=observed&np.isfinite(x)
   if ok.sum()<10 or np.ptp(x[ok])==0:continue
   rows.append(dict(gene=str(symbols[column[gene]]),ensembl=gene,feature=str(feature),node=int(node),n=int(ok.sum()),
                    expression_measured_rho=float(spearmanr(x[ok],y[ok]).statistic),
                    expression_predicted_rho=float(spearmanr(x[ok],predicted[ok,j]).statistic)))
 pairs=pd.DataFrame(rows)
 pairs['named_example']=[(g,f) in NAMED for g,f in zip(pairs.gene,pairs.feature)]
 pairs['predicted_stronger']=pairs.expression_predicted_rho.abs()>pairs.expression_measured_rho.abs()
 assert pairs.named_example.sum()==len(NAMED)
 # Per metabolite: samples and CAMP studies with a measurement, and the median link over its enzyme genes.
 coverage=pd.DataFrame([dict(feature=str(f),node=int(n),samples=int(np.isfinite(measured[:,j]).sum()),
                             studies=int(len(np.unique(groups[np.isfinite(measured[:,j])]))))
                        for j,(f,n) in enumerate(zip(features,nodes))])
 metabolites=(pairs.groupby('feature').agg(genes=('gene','size'),median_measured_rho=('expression_measured_rho','median'),
                                           median_predicted_rho=('expression_predicted_rho','median')).reset_index())
 metabolites['difference']=metabolites.median_predicted_rho-metabolites.median_measured_rho
 metabolites=metabolites.merge(coverage[['feature','samples','studies']],on='feature',how='left')
 membership=pd.read_csv(DATA/'biology_graph_memberships.csv')[['feature','pathway']].drop_duplicates()
 pathways=(membership.merge(metabolites,on='feature').groupby('pathway')
           .agg(metabolites=('feature','size'),pairs=('genes','sum'),median_measured_rho=('median_measured_rho','median'),
                median_predicted_rho=('median_predicted_rho','median'),median_difference=('difference','median')).reset_index())
 frames=[]
 for gene,feature in EXAMPLES:
  e=pairs[pairs.gene.eq(gene)&pairs.feature.eq(feature)].iloc[0]
  j=list(features).index(feature);y=measured[:,j];ok=np.isfinite(y)
  frames.append(pd.DataFrame(dict(gene=gene,feature=feature,sample=oof['sample_ids'][ok],study=groups[ok],
                                  expression=expression[ok,column[e.ensembl]],measured=y[ok],predicted=predicted[ok,j])))
 return {'biology_enzyme_metabolite_pairs.csv':pairs,'biology_metabolite_coverage.csv':coverage,
         'biology_metabolite_gene_links.csv':metabolites,'biology_pathway_gene_links.csv':pathways,
         'biology_example_pairs.csv':pd.concat(frames,ignore_index=True)}

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);tables=compute()
 for name,frame in tables.items():frame.to_csv(a.output/name,index=False)
 print('Wrote',len(tables),'tables to',a.output)
