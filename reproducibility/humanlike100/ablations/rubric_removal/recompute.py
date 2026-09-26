"""Recompute the eight stored rubric/output-dimension removal comparisons."""
from pathlib import Path
import argparse, collections, csv, hashlib, importlib.util, json, sys

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('hear_humanlike_numeric',HERE.parents[1]/'recompute.py')
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
read_labels,metrics,MODEL_COLUMNS=shared.read_labels,shared.metrics,shared.MODEL_COLUMNS
DEFAULT_LABELS,sample_sort_key,read_mapping=shared.DEFAULT_LABELS,shared.sample_sort_key,shared.read_mapping

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',type=Path,default=DEFAULT_LABELS,help='Mean-score CSV override; defaults to bundled Humanlike-100 labels.')
    parser.add_argument('--results',type=Path,default=HERE.parents[3]/'evaluation_results/humanlike100/predictions')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--mapping',choices=['paper','semantic'],default='paper')
    args=parser.parse_args()
    labels=read_labels(args.labels)
    configs=json.loads((HERE/'configurations.json').read_text(encoding='utf-8'))
    mapping=read_mapping(args.mapping)
    groups=collections.defaultdict(lambda:collections.defaultdict(list));seen=set()
    with (args.results/'rubric_removal.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            slug=row['condition'];sample=row['sample'];attempt=int(row['repeat'])
            key=(slug,sample,attempt)
            if key in seen:raise ValueError('Duplicate prediction attempt')
            seen.add(key)
            omitted=configs['conditions'][slug]['design']['omitted_dimension']
            scores={}
            for field,dimension in MODEL_COLUMNS.items():
                if dimension==omitted:
                    if row[field]!='':raise ValueError('Omitted dimension has an unexpected score')
                else:
                    value=float(row[field])
                    if not value.is_integer() or not 1<=value<=5:raise ValueError('Invalid retained score')
                    scores[field]=value
            groups[slug][sample].append((attempt,scores))
    if set(groups)!=set(configs['conditions']):raise ValueError('Unexpected condition set')
    report={'labels_sha256':hashlib.sha256(args.labels.read_bytes()).hexdigest(),
            'predictions_sha256':hashlib.sha256((args.results/'rubric_removal.csv').read_bytes()).hexdigest(),
            'mapping':args.mapping,
            'aggregation':'Arithmetic mean of three valid outputs.',
            'scope':'Joint rubric/output-dimension variants; original audio and base evidence retained.',
            'conditions':{}}
    for slug,samples in sorted(groups.items()):
        if set(samples)!=set(labels):raise ValueError('Prediction/label ID mismatch: '+slug)
        means={}
        for sample,values in samples.items():
            if len(values)!=3:raise ValueError('Expected three valid outputs per sample')
            selected=[v for _,v in sorted(values)[:3]]
            means[sample]={k:sum(v[k] for v in selected)/3 for k in selected[0]}
        ids=sorted(samples,key=sample_sort_key);fields=list(next(iter(means.values())))
        measured={k:metrics([means[i][k] for i in ids],[labels[i][mapping[k]] for i in ids]) for k in fields}
        expected=configs['conditions'][slug]['paper_overall_rounded']
        actual=measured['overall']
        matches=all(f'{actual[k]:.3f}'==f'{expected[k]:.3f}' for k in ['pearson','spearman'])
        report['conditions'][slug]={'samples':len(ids),'valid_outputs':sum(len(v) for v in samples.values()),
            'metrics':measured,'paper_overall_matches_at_three_decimals':matches}
    text=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text,encoding='utf-8')
        print('Wrote aggregate-only rubric-removal check:',args.output)
    else:print(text,end='')

if __name__=='__main__':main()
