"""Build a data-only archive from frozen masks; no inference, outcome files or repairs.

The script filters original source indices, preserves all dataset field values,
and emits source/filtered index maps. It does not repeat scientific validation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {'bigobench':('BigOBench','problem_id'), 'effibench':('Effibench','id'), 'mbpp':('mbpp','task_id')}
MAIN = ['original','iso_affine','synonym_20','synonym_40','deadcode']
EXPECTED = {'bigobench':(640,621,577,302,281),'effibench':(338,322,293,322,293),'mbpp':(257,241,240,241,240)}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def canonical(row):
    return json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()

def csv_bytes(rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return f.getvalue().encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root',type=Path,required=True)
    parser.add_argument('--followup-root',type=Path,required=True,help='Directory containing the two frozen gemma_*_followup directories')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--validation-summary',type=Path,required=True,help='Successful validate_io_datasets.py validation_summary.json')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    validation=json.loads(args.validation_summary.read_text())
    assert not validation['prior_main_mask_differences'] and not validation['prior_common_mask_differences']
    assert validation['common_counts']=={d:v[2] for d,v in EXPECTED.items()}
    mainrows=list(csv.DictReader((ROOT/'manifests/io_cohort_manifest.csv').open()))
    commonrows=list(csv.DictReader((ROOT/'manifests/alternative_row_mask.csv').open()))
    mainmask={(r['Dataset'].lower(),int(r['RowIndex'])):r for r in mainrows}
    commonmask={(r['Dataset'],int(r['SourceRowIndex'])):r for r in commonrows}
    files=[];sourcefiles=[];identities=[];checksums={};archive=args.output/'validated_morphed_datasets.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        def write(name,data):
            z.writestr(name,data);checksums[name]=hashlib.sha256(data).hexdigest()
        for ds,(folder,idfield) in DATASETS.items():
            n,mainn,commonn,mainids,commonids=EXPECTED[ds]
            for condition in MAIN+['iso_base_conv','iso_cubic']:
                cohort='alternative_common' if condition in ('iso_base_conv','iso_cubic') else 'main_affine'
                source,=(args.archive_root/'datasets'/folder/condition).glob('*.jsonl')
                name=f'datasets/{cohort}/{ds}/{condition}.jsonl'
                sourcefiles.append({'dataset':ds,'condition':condition,'source_file':str(source.relative_to(args.archive_root)),'source_sha256':sha(source),'bytes':source.stat().st_size})
                h=hashlib.sha256();kept=0;seen=0;ids=set()
                with z.open(name,'w') as out,source.open() as stream:
                    for i,line in enumerate(stream):
                        row=json.loads(line);seen+=1
                        assert str(row[idfield])==mainmask[(ds,i)]['RecordID']
                        keep=(commonmask[(ds,i)]['CommonRetained']=='1') if cohort=='alternative_common' else mainmask[(ds,i)]['Decision']=='retain'
                        if not keep:continue
                        raw=canonical(row)+b'\n';out.write(raw);h.update(raw);ids.add(str(row[idfield]))
                        identities.append({'Dataset':ds,'Condition':condition,'Cohort':cohort,'SourceRowIndex':i,'FilteredRowIndex':kept,'RecordID':str(row[idfield]),'CanonicalRowSHA256':hashlib.sha256(raw[:-1]).hexdigest(),'File':name})
                        kept+=1
                assert seen==n and kept==(commonn if cohort=='alternative_common' else mainn)
                assert len(ids)==(commonids if cohort=='alternative_common' else mainids)
                checksums[name]=h.hexdigest();files.append({'file':name,'records':kept,'distinct_ids':len(ids),'sha256':h.hexdigest(),'source_records':n,'condition':condition,'cohort':cohort})
                print(ds,condition,kept,flush=True)
        for directory in ('gemma_architecture_followup','gemma_partial_contract_followup'):
            source=args.followup_root/directory
            design=json.loads((source/'design.json').read_text());payload=source/'prompts_and_oracles.jsonl'
            assert sha(payload)==design['payload_sha256']
            rows=[json.loads(l) for l in payload.open()]
            for ds in DATASETS:
                selected=[r for r in rows if r['dataset']==ds]
                assert len({r['problem_id'] for r in selected})==50
                assert all(mainmask[(ds,r['row_index'])]['Decision']=='retain' for r in selected)
            for r in rows:
                assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
                assert not {'generated_solution','raw_llm_output','pass','response'} & r.keys()
            for filename in ['design.json','prompts_and_oracles.jsonl']:
                write(f'followup/{directory}/{filename}',(source/filename).read_bytes())
            if directory=='gemma_partial_contract_followup':
                validation=json.loads((source/'contract_validation.json').read_text());assert validation['passed']
                write(f'followup/{directory}/contract_validation.json',(source/'contract_validation.json').read_bytes())
            files.append({'file':f'followup/{directory}/prompts_and_oracles.jsonl','records':len(rows),'distinct_tasks':150,'conditions':design['conditions'],'sha256':sha(payload)})
        write('validation/automated_io_summary.json',args.validation_summary.read_bytes())
        write('manifests/main_affine_mask.csv',csv_bytes(mainrows))
        write('manifests/common_alternative_mask.csv',csv_bytes(commonrows))
        write('manifests/filtered_row_identities.csv',csv_bytes(identities))
        write('manifests/source_provenance.json',json.dumps(sourcefiles,indent=2).encode())
        write('manifests/dataset_inventory.json',json.dumps(files,indent=2).encode())
        for name in ('README.txt','SOURCE_AND_LICENSE_STATUS.json'):
            write(name,(args.output/name).read_bytes())
        write('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(checksums.items())).encode())
    manifest={'status':'prepared_locally_not_uploaded','archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'dataset_files':files,'validation':'Automated/scripted checks only; retained transformed prompts/contracts have NOT received human validation.','no_model_generations_or_results':True,'code_repository':'https://github.com/pkrajput/isomorphic_prompts','common_original_affine_policy':'Select common-mask SourceRowIndex identities from main Original/Affine using filtered_row_identities.csv; no redundant copies stored.'}
    (args.output/'deposit_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.output/'ARCHIVE_SHA256SUMS').write_text(f"{manifest['sha256']}  {archive.name}\n")
    print(json.dumps({'archive':str(archive),'bytes':manifest['bytes'],'sha256':manifest['sha256']}))


if __name__=='__main__':main()
