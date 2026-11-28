"""Plot saved synthetic-control instruction counts; no program/model execution."""
from pathlib import Path
import ast
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
    'font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7})

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evidence/dynamic_opcode_pilot'
OUT=ROOT/'figures_dynamic_paper'


def main():
    OUT.mkdir(exist_ok=True)
    summary=json.loads((DATA/'summary.json').read_text())
    controls={r['task_id']:r for r in summary['synthetic_controls']}
    requests={r['id']:r for r in map(json.loads,(DATA/'requests.jsonl').open()) if r['group']=='control'}
    fig,axes=plt.subplots(1,2,figsize=(4.72,2.30));rows=[]
    choices=[('duplicate_algorithm','(a) Duplicate detection',('Pairwise comparisons','Set-based scan')),
             ('loop_count','(b) Loop-repetition control',('range(n)','range(n²)'))]
    for ax,(kind,title,labels) in zip(axes,choices):
        r=controls[kind];request=requests[f"control/{kind}/{r['a']}"];sizes=[]
        for test in request['oracle']['test_list']:
            node=ast.parse(test).body[0].test.left.args[0]
            sizes.append(node.value if isinstance(node,ast.Constant) else node.args[0].args[0].value)
        assert len(sizes)==len(r['tests'])
        for field,label,color,marker,linestyle in zip(['original_count','other_count'],labels,['0.0','0.4'],['o','s'],['-','--']):
            values=[t[field] for t in r['tests']]
            ax.plot(sizes,values,color=color,marker=marker,linestyle=linestyle,label=label,lw=1.1,ms=3.5)
            for n,v in zip(sizes,values):
                ax.annotate(f'{v:,}',(n,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6.5,color=color)
        ax.set_xscale('log',base=2);ax.set_yscale('log')
        ax.set_xticks(sizes,[str(n) for n in sizes]);ax.set_xlim(5.7,180);ax.set_ylim(40,230000)
        ax.set_xlabel('Input size n');ax.set_ylabel('Executed Python instructions');ax.set_title(title)
        ax.legend(fontsize=6.5,loc='upper left');ax.grid(axis='y',alpha=.15)
        for n,t in zip(sizes,r['tests']):
            rows.append({'Control':kind,'InputSize':n,'FirstImplementation':r['a'],
                'SecondImplementation':r['b'],'FirstInstructions':t['original_count'],
                'SecondInstructions':t['other_count'],'DynamicJSD':t['dynamic_jsd'],'StaticJSD':r['static_jsd']})
    fig.tight_layout();fig.savefig(OUT/'complexity_controls.pdf');fig.savefig(OUT/'complexity_controls.png',dpi=300)
    with (OUT/'complexity_control_measurements.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(OUT/'complexity_controls.pdf')


if __name__=='__main__':main()
