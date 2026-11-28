"""Stage released filtered data for fresh historical-runner jobs with explicit index maps."""
from pathlib import Path
import argparse,csv,json,hashlib

TOP={'bigobench':'BigOBench','effibench':'Effibench','mbpp':'mbpp'}
STEM={'bigobench':'time_complexity_test_set','effibench':'prompts_tests_python3','mbpp':'mbpp_sanitized'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-root',type=Path,required=True)
    parser.add_argument('--cohort',choices=['main_affine','alternative_common'],required=True)
    parser.add_argument('--dataset',choices=list(TOP),required=True)
    parser.add_argument('--conditions',nargs='+',default=['original','iso_affine'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise SystemExit('Choose a new output directory; never mix filtered and archived jobs')
    identities=list(csv.DictReader((args.release_root/'manifests/filtered_row_identities.csv').open()))
    common={(r['Dataset'],int(r['SourceRowIndex'])) for r in csv.DictReader((args.release_root/'manifests/common_alternative_mask.csv').open()) if r['CommonRetained']=='1'}
    allowed={'original','iso_affine','iso_base_conv','iso_cubic'} if args.cohort=='alternative_common' else {'original','iso_affine','synonym_20','synonym_40','deadcode'}
    if not set(args.conditions)<=allowed:raise SystemExit('Condition is not part of this cohort')
    pending=[];mapping=[]
    for condition in args.conditions:
        refs=sorted((r for r in identities if r['Dataset']==args.dataset and r['Condition']==condition),key=lambda r:int(r['FilteredRowIndex']))
        if not refs:raise SystemExit(f'Missing condition: {condition}')
        source=args.release_root/refs[0]['File']
        rows=[json.loads(line) for line in source.open()]
        if len(rows)!=len(refs):raise SystemExit('Dataset/index-map size mismatch')
        chosen=[]
        for row,ref in zip(rows,refs):
            canonical=json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
            if hashlib.sha256(canonical).hexdigest()!=ref['CanonicalRowSHA256']:raise SystemExit('Canonical row hash mismatch')
            source_index=int(ref['SourceRowIndex'])
            if args.cohort=='alternative_common' and (args.dataset,source_index) not in common:continue
            mapping.append({'Dataset':args.dataset,'Condition':condition,'NewRowIndex':len(chosen),'SourceRowIndex':source_index,'RecordID':ref['RecordID'],'CanonicalRowSHA256':ref['CanonicalRowSHA256']})
            chosen.append(row)
        filename=STEM[args.dataset]+('.iso.jsonl' if condition.startswith('iso_') else '.jsonl')
        pending.append((args.output/TOP[args.dataset]/condition/filename,chosen))
    for destination,rows in pending:
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('w') as f:
            for row in rows:f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n')
    with (args.output/'row_index_map.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(mapping[0]));writer.writeheader();writer.writerows(mapping)
    print(f'Staged {len(mapping)} task-condition rows; saved row_index_map.csv. Use a NEW results directory.')

if __name__=='__main__':main()
