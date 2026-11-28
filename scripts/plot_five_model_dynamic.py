"""Five-model dynamic figures on matched tasks and all available cohorts.

Reads saved trace summaries only. Exports monochrome vector PDFs at the
manuscript's text width; no manuscript prose, inference, or data repair.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'evidence/dynamic_opcode_full'
NEW=ROOT/'evidence/gemma_architecture_followup'
OUT=ROOT/'figures_dynamic_five_models'
MODELS=['codestral-22b','gemma-4-31b-it','gemma-4-26b-a4b-it','gemini-2.0-flash','gemini-2.5-flash']
NAMES=['Codestral\n22B','Gemma 4\n31B','Gemma 4\n26B A4B','Gemini 2.0\nFlash','Gemini 2.5\nFlash']
DATASETS=['bigobench','effibench','mbpp']
DS_NAMES={'bigobench':'BigOBench','effibench':'EffiBench','mbpp':'MBPP'}
CONDITIONS=['Original','Syn-20%','Syn-40%','ISO']
STYLES={'Original':('0.0','-'),'ISO':('0.20','--'),'Syn-20%':('0.35',':'),'Syn-40%':('0.50','-.')}
BOX_COLORS={'ISO':'#c7c7c7','Syn-20%':'#aeaeae','Syn-40%':'#999999'}


def architecture_groups(fig,axes):
    for label,first,last in [('Dense',0,1),('MoE',2,4)]:
        x=(axes[0,first].get_position().x0+axes[0,last].get_position().x1)/2
        fig.text(x,.992,label,ha='center',va='top',fontsize=7.2,fontweight='bold')
    x=(axes[0,1].get_position().x1+axes[0,2].get_position().x0)/2
    fig.add_artist(plt.Line2D([x,x],[axes[-1,0].get_position().y0,axes[0,0].get_position().y1],
        transform=fig.transFigure,color='0.65',linewidth=.5,linestyle=':'))


def entropy_figure(entropy):
    fig,axes=plt.subplots(6,5,figsize=(5.14,7.25),squeeze=False)
    fig.subplots_adjust(left=.10,right=.995,top=.925,bottom=.09,hspace=.49,wspace=.16)
    handles=None
    for di,ds in enumerate(DATASETS):
        vals=entropy.loc[entropy.Dataset==ds,'Entropy']
        pad=max(.15,.08*(vals.max()-vals.min()));limits=(max(0,vals.min()-pad),vals.max()+pad)
        grid=np.linspace(*limits,600)
        for si,status in enumerate(['Pass','All']):
            row=si*len(DATASETS)+di;peak=0
            for col,model in enumerate(MODELS):
                ax=axes[row,col];data=entropy[(entropy.Dataset==ds)&(entropy.Model==model)]
                if status=='Pass':data=data[data.Status=='Pass']
                for condition in CONDITIONS:
                    samples=data.loc[data.Condition==condition,'Entropy'].to_numpy()
                    color,line=STYLES[condition]
                    if len(samples)>1 and np.std(samples)>1e-10:
                        density=gaussian_kde(samples,bw_method='scott')(grid);peak=max(peak,float(density.max()))
                        ax.plot(grid,density,color=color,ls=line,lw=.8,label=condition)
                    elif len(samples):ax.axvline(samples[0],color=color,ls=line,lw=.8,label=condition)
                if row==0:ax.set_title(NAMES[col],fontsize=6.5,fontweight='bold',pad=8)
                ax.set_xlim(limits);ax.xaxis.set_major_locator(MaxNLocator(3,integer=True))
                ax.yaxis.set_major_locator(MaxNLocator(2));ax.tick_params(length=2,width=.5,pad=2)
                if col:ax.tick_params(labelleft=False)
                if handles is None:handles=ax.get_legend_handles_labels()
            for ax in axes[row]:ax.set_ylim(0,max(.1,peak*1.06))
            box=axes[row,0].get_position()
            fig.text(.012,(box.y0+box.y1)/2,DS_NAMES[ds]+' · '+('Working' if status=='Pass' else 'Combined'),
                rotation=90,ha='center',va='center',fontsize=6.3)
    fig.text(.54,.052,'Shannon entropy (bits)',ha='center',fontsize=7)
    fig.legend(*handles,loc='lower center',bbox_to_anchor=(.54,.003),ncol=4,
        frameon=False,fontsize=6.5,handlelength=2.5,columnspacing=1.3)
    y=(axes[2,0].get_position().y0+axes[3,0].get_position().y1)/2
    fig.add_artist(plt.Line2D([.065,.995],[y,y],transform=fig.transFigure,
        color='0.65',linewidth=.5,linestyle=':'))
    architecture_groups(fig,axes)
    return fig


def jsd_figure(jsd):
    fig,axes=plt.subplots(3,5,figsize=(5.14,5.65),squeeze=False)
    fig.subplots_adjust(left=.10,right=.995,top=.90,bottom=.12,hspace=.70,wspace=.16)
    for row,ds in enumerate(DATASETS):
        for col,model in enumerate(MODELS):
            ax=axes[row,col]
            for pos,condition in enumerate(CONDITIONS[1:],1):
                vals=jsd.loc[(jsd.Dataset==ds)&(jsd.Model==model)&(jsd.Condition==condition),'JSD']
                if len(vals):
                    ax.boxplot([vals],positions=[pos],widths=.60,patch_artist=True,whis=1.5,showfliers=True,
                        boxprops=dict(facecolor=BOX_COLORS[condition],edgecolor='0.2',linewidth=.6),
                        medianprops=dict(color='black',linewidth=.75),whiskerprops=dict(color='0.2',linewidth=.6),
                        capprops=dict(color='0.2',linewidth=.6),
                        flierprops=dict(marker='.',markersize=1.8,markeredgewidth=0,markerfacecolor='0.35',alpha=.45))
                else:ax.text(pos,.45,'No\npair',ha='center',va='center',fontsize=6)
            ax.set(xlim=(.35,3.65),ylim=(-.035,1.02),yticks=np.arange(0,1.01,.2))
            ax.set_xticks([1,2,3],['Syn\n20%','Syn\n40%','ISO']);ax.tick_params(length=2,width=.5,pad=2)
            if row==0:ax.set_title(NAMES[col],fontsize=6.5,fontweight='bold',pad=8)
            if col:ax.tick_params(labelleft=False)
            else:ax.set_ylabel('JSD',fontsize=7)
        bounds=axes[row,2].get_position()
        fig.text(.54,bounds.y0-.09,f'({chr(97+row)}) {DS_NAMES[ds]}',ha='center',fontsize=8)
    architecture_groups(fig,axes)
    return fig


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6.5,'axes.linewidth':.6,
        'xtick.labelsize':6,'ytick.labelsize':6,'pdf.fonttype':42,'ps.fonttype':42})
    design=json.loads((NEW/'design.json').read_text());report=json.loads((NEW/'dynamic/summary.json').read_text())
    assert report['state']=='complete' and report['observations']==6000
    selected={(ds,r['row_index']) for ds,tasks in design['selected_tasks'].items() for r in tasks}
    data={name:pd.concat([pd.read_csv(OLD/name),pd.read_csv(NEW/'dynamic'/name)],ignore_index=True)
          for name in ['entropy_plot_records.csv','jsd_plot_records.csv']}
    for name,frame in data.items():
        data[name]=frame[frame.Model.isin(MODELS)].copy()
    for scope in ['matched','all_available']:
        out=OUT/scope;out.mkdir(parents=True,exist_ok=True)
        frames={name:frame[[tuple(x) in selected for x in frame[['Dataset','RowIndex']].itertuples(index=False,name=None)]].copy()
                if scope=='matched' else frame.copy() for name,frame in data.items()}
        entropy,jsd=(frames[name] for name in ['entropy_plot_records.csv','jsd_plot_records.csv'])
        for name,frame in frames.items():frame.to_csv(out/name,index=False)
        summary=jsd.groupby(['Model','Dataset','Condition']).JSD.agg(N='size',Median='median',
            P90=lambda x:x.quantile(.9),NearZeroPercent=lambda x:100*(x<=.01).mean()).reset_index()
        summary.to_csv(out/'jsd_summary.csv',index=False)
        summary[summary.Condition=='ISO'].to_csv(out/'table5_dynamic_summary.csv',index=False)
        figs=[entropy_figure(entropy),jsd_figure(jsd)]
        for fig,stem in zip(figs,['Figure_5_five_models','Figure_6_five_models']):
            fig.savefig(out/(stem+'.pdf'),facecolor='white');fig.savefig(out/(stem+'.png'),dpi=300,facecolor='white')
        with PdfPages(out/'Figures_5_and_6_five_models.pdf') as pdf:
            for fig in figs:pdf.savefig(fig)
        plt.close('all')
        method={'scope':scope,'models':MODELS,'condition_order':CONDITIONS,
            'architecture_groups':{'Dense':MODELS[:2],'MoE':MODELS[2:]},
            'entropy_row_order':[f'{status}: {ds}' for status in ['Working','Combined'] for ds in DATASETS],
            'tasks':
            'Same preselected 50 retained records (distinct problem IDs) per dataset for all five models.' if scope=='matched' else
            'Historical models use all recovered retained records (621/322/241); Gemma models use 50 per dataset. Cohort sizes differ.',
            'measurement':'Same dynamic tracing, full-suite passing eligibility, and shared public/private BigOBench workload as the current paper. All five saved completion multiplicities retained.',
            'source_files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [OLD/'entropy_plot_records.csv',OLD/'jsd_plot_records.csv',NEW/'dynamic/entropy_plot_records.csv',NEW/'dynamic/jsd_plot_records.csv']},
            'paper_modified':False,'new_model_calls':0}
        (out/'method.json').write_text(json.dumps(method,indent=2)+'\n')
        print(out/'Figures_5_and_6_five_models.pdf',flush=True)
    scores=pd.concat([pd.read_csv(NEW/'pass1.csv'),pd.read_csv(NEW/'matched_historical_baselines.csv')])
    scores[scores.Model.isin(MODELS)].to_csv(OUT/'matched_pass1.csv',index=False)


if __name__=='__main__':main()
