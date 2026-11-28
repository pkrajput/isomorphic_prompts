#!/usr/bin/env python3
"""Independent data-only validation. No candidate execution, inference, or repairs."""
import ast,csv,hashlib,json,re,sys,zipfile,shutil
from pathlib import Path
from functools import lru_cache
from collections import Counter
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive-root',type=Path,required=True,help='Original unfiltered archive with datasets/ subdirectory')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--verify-saved-prompts',action='store_true',help='Also verify archived Gemini base/cubic prompt-outcome identities; requires private saved logs')
parser.add_argument('--write-filtered',action='store_true',help='Also export all four common-cohort dataset conditions')
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
RAW=args.archive_root
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
PKG=OUT
sys.path.insert(0,str(ROOT/'change_prompts'))
from iso_transforms import AffineIntTransform,BaseKIntTransform,CubicIntTransform
from adapters.mbpp import MBPPAdapter
PAT=re.compile(r'(?<![.\d])(-?\d+)(?![.\d])')
FAMILIES={'affine':AffineIntTransform(),'base_conv':BaseKIntTransform(),'cubic':CubicIntTransform()}
DS={'bigobench':('BigOBench','problem_id','description'),'effibench':('Effibench','id','prompt'),'mbpp':('mbpp','task_id','prompt')}
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def unpack(x):return json.loads(x) if isinstance(x,str) else x
def csvout(name,rows):
 with (PKG/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class TokenRelease:
 """Same regex and released per-token methods, no replacement rematching.
 Reverse-slice and regex substitution on the original disjoint matches are
 equivalent. Cache released results, including failures, for large payloads.
 """
 def __init__(self,t,p):self.t=t;self.p=p;self.crosschecks=0
 @lru_cache(maxsize=200000)
 def token(self,s,inverse):return (self.t.inverse if inverse else self.t.forward)(s,self.p)
 def forward(self,s,p):return PAT.sub(lambda m:self.token(m[0],False),s)
 def inverse(self,s,p):return PAT.sub(lambda m:self.token(m[0],True),s)
oldmain={(r['Dataset'].lower(),int(r['RowIndex'])):r for r in csv.DictReader((ROOT/'manifests/io_cohort_manifest.csv').open())}
oldalt={(r['Dataset'],int(r['SourceRowIndex'])):r for r in csv.DictReader((ROOT/'manifests/alternative_row_mask.csv').open())}
checks=[];mask=[];provenance=[];reports=[];identities=[];generation_reports=[]
adapter=MBPPAdapter()
for ds,(folder,idfield,promptfield) in DS.items():
 paths={c:next((RAW/'datasets'/folder/('original' if c=='original' else 'iso_'+c)).glob('*.jsonl')) for c in ('original',*FAMILIES)}
 originals=[json.loads(l) for l in paths['original'].open()]
 allrows={'original':originals};familyok={};familyreasons={}
 for condition,path in paths.items():provenance.append({'Path':str(path),'SHA256':sha(path),'Bytes':path.stat().st_size,'Role':'source_dataset'})
 for family,release in FAMILIES.items():
  rows=[json.loads(l) for l in paths[family].open()];allrows[family]=rows
  assert len(rows)==len(originals)
  counts=Counter();passes=[];reasonslist=[];wrappers={}
  for i,(original,row) in enumerate(zip(originals,rows)):
   reasons=[];p=row.get('iso_params',{});pk=json.dumps(p,sort_keys=True)
   if pk not in wrappers:wrappers[pk]=TokenRelease(release,p)
   t=wrappers[pk];counts['rows']+=1
   assert str(row[idfield])==str(original[idfield])==oldmain[(ds,i)]['RecordID']
   if any(row.get(k)!=v for k,v in original.items()):reasons.append('original_fields_mismatch')
   if row.get('iso_applied') is not True:reasons.append('transform_not_applied')
   else:
    prompt=row.get('prompt_with_contract','')
    if original[promptfield].strip() not in prompt:reasons.append('original_prompt_mismatch')
    if release.contract(p).strip() not in prompt:reasons.append('encoding_contract_mismatch')
    try:
     if ds=='mbpp':
      tests=adapter.extract_tests(row);regen,samples=adapter.apply_transform_to_tests(tests,t,p)
      for test in tests:
       call,expected,_=adapter._extract_values_from_assert(test)
       if not call or not expected:reasons.append('unsupported_assertion_adapter')
       elif not re.match(r'\w+\s*\((.*)\)$',call):reasons.append('unsupported_function_call_adapter')
      for test in unpack(row['tests_transformed']):
       try:ast.parse(test)
       except SyntaxError:reasons.append('transformed_assertion_syntax')
     else:
      tests=unpack(row['tests' if ds=='bigobench' else 'generated_tests'])
      def convert(test):return {k:t.forward(v,p) if k in ('input','output') else v for k,v in test.items()}
      if isinstance(tests,dict):
       regen={k:[convert(x) for x in tests.get(k,[])] for k in ('public_tests','private_tests')};flat=tests.get('public_tests',[])+tests.get('private_tests',[])
      else:flat=tests;regen=[convert(x) for x in tests]
      samples=[test[k] for test in flat for k in ('input','output') if k in test]
     if not samples:reasons.append('no_supported_io_samples')
     if regen!=unpack(row['tests_transformed']):reasons.append('stored_transformation_mismatch')
     for s in samples:
      enc=t.forward(s,p);dec=t.inverse(enc,p);counts['payloads_checked']+=1
      if len(s)<1000 and t.crosschecks<100:
       assert enc==release.forward(s,p) and dec==release.inverse(enc,p)
       t.crosschecks+=1;counts['whole_payload_release_crosschecks']+=1
      if dec!=s:reasons.append('failed_exact_io_roundtrip');counts['failed_payloads']+=1
    except (ValueError,OverflowError) as e:reasons.append('numeric_conversion_error')
   reasons=sorted(set(reasons));passes.append(not reasons);reasonslist.append(reasons)
   checks.append({'Dataset':ds,'Condition':family,'SourceRowIndex':i,'RecordID':str(original[idfield]),'Passed':int(not reasons),'Reasons':';'.join(reasons)})
   counts.update(reasons)
  familyok[family]=passes;familyreasons[family]=reasonslist
  reports.append({'dataset':ds,'family':family,**counts,'passed':sum(passes)})
  print(ds,family,reports[-1],flush=True)
 # Independently verify saved full-run Gemini prompt and result identities.
 # Outcomes are used only for identity/parameters; no success flag is read.
 for family in (('base_conv','cubic') if args.verify_saved_prompts else ()):
  rfolder=RAW/'results/gemini-2.0-flash'/(ds+'_iso_'+family)
  pairmaps={};excluded=Counter()
  for kind in ('generations','tests'):
   path=next((rfolder/kind).glob('*__n5.jsonl'));pairs={}
   provenance.append({'Path':str(path),'SHA256':sha(path),'Bytes':path.stat().st_size,'Role':'identity_only_'+kind})
   latest={}
   for line in path.open():
    rec=json.loads(line)
    if 'prefix' in (rec.get('iso_params') or {}):excluded[kind]+=1;continue
    key=(rec['row_index'],rec['completion_index'])
    if key in latest:excluded[kind+'_superseded_lines']+=1
    latest[key]={k:rec.get(k) for k in ('row_index','completion_index','problem_id','iso_params','prompt_used','n_generations','temperature')}
   for rec in latest.values():
    i=rec['row_index'];ci=rec['completion_index'];row=allrows[family][i]
    expected_id=row[idfield] if isinstance(row[idfield],str) and row[idfield] else digest(f'{paths[family].name}:{i}'.encode())[:16]
    assert str(rec['problem_id'])==expected_id,(ds,family,kind,i,'id')
    assert rec['iso_params']==row.get('iso_params'),(ds,family,kind,i,'params')
    if kind=='generations':
     assert row.get('prompt_with_contract',row[promptfield]).strip() in rec['prompt_used']
     assert rec['n_generations']==5 and rec['temperature']==0
    pairs[(i,ci)]=(str(rec['problem_id']),json.dumps(rec['iso_params'],sort_keys=True))
   pairmaps[kind]=pairs
  assert pairmaps['generations']==pairmaps['tests']
  assert set(pairmaps['generations'])=={(i,c) for i in range(len(originals)) for c in range(5)}
  generation_reports.append({'dataset':ds,'family':family,'verified_pairs':len(pairmaps['generations']),'excluded_prototype_lines':dict(excluded)})
 keep=[all(familyok[f][i] for f in FAMILIES) for i in range(len(originals))]
 seq=0
 for i,original in enumerate(originals):
  reasons=[f+':'+r for f in FAMILIES for r in familyreasons[f][i]]
  sourceid=f'{ds}:{i:06d}:'+digest(canon(original))
  mask.append({'Dataset':ds,'SourceRowIndex':i,'RecordID':str(original[idfield]),'StableRowID':sourceid,'OriginalCanonicalSHA256':digest(canon(original)),'AffinePassed':int(familyok['affine'][i]),'BasePassed':int(familyok['base_conv'][i]),'CubicPassed':int(familyok['cubic'][i]),'CommonRetained':int(keep[i]),'FilteredRowIndex':seq if keep[i] else '', 'Reasons':';'.join(reasons),'MatchesPriorMainMask':int(familyok['affine'][i]==(oldmain[(ds,i)]['Decision']=='retain')),'MatchesPriorCommonMask':int(keep[i]==bool(int(oldalt[(ds,i)]['CommonRetained'])))})
  if keep[i]:seq+=1
 for condition,rows in allrows.items():
  dest=PKG/'datasets'/ds/(condition+'.jsonl');dest.parent.mkdir(parents=True,exist_ok=True)
  from contextlib import nullcontext
  with (dest.open('wb') if args.write_filtered else nullcontext(None)) as f:
   for i,row in enumerate(rows):
    identities.append({'Dataset':ds,'Condition':condition,'SourceRowIndex':i,'RecordID':str(row[idfield]),'RowCanonicalSHA256':digest(canon(row)),'PromptSHA256':digest(row.get('prompt_with_contract',row[promptfield]).strip().encode()),'IsoParamsJSON':json.dumps(row.get('iso_params',{}),sort_keys=True),'CommonRetained':int(keep[i])})
    if keep[i] and f is not None:f.write(canon(row)+b'\n')
 print('COMMON',ds,sum(keep),'unique IDs',len({str(r[idfield]) for i,r in enumerate(originals) if keep[i]}),flush=True)
csvout('row_mask.csv',mask);csvout('exclusions.csv',[r for r in mask if not r['CommonRetained']]);csvout('family_checks.csv',checks);csvout('row_identities.csv',identities);csvout('source_provenance.csv',provenance)
summary={'checks':reports,'saved_prompt_outcome_identity_checks':generation_reports,'common_counts':{ds:sum(r['CommonRetained'] for r in mask if r['Dataset']==ds) for ds in DS},'common_unique_ids':{ds:len({r['RecordID'] for r in mask if r['Dataset']==ds and r['CommonRetained']}) for ds in DS},'prior_main_mask_differences':[r for r in mask if not r['MatchesPriorMainMask']],'prior_common_mask_differences':[r for r in mask if not r['MatchesPriorCommonMask']]}
(PKG/'validation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['common_counts']),flush=True)

if summary['prior_main_mask_differences'] or summary['prior_common_mask_differences']:
 raise SystemExit('Derived cohort differs from the frozen masks; inspect validation_summary.json')
