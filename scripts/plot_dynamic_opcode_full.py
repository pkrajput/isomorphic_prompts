"""Full dynamic Figures 5/6 in the current paper's panel layout and styling."""
from pathlib import Path
import argparse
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
DATA=ROOT/'evidence/dynamic_opcode_full'
parser=argparse.ArgumentParser()
parser.add_argument('--paper',action='store_true',help='Three-model paper layout; preserve the full-model exploratory exports')
args=parser.parse_args()
OUT=ROOT/'figures_dynamic_paper' if args.paper else DATA/'figures_5_6'
OUT.mkdir(exist_ok=True)
DS=['bigobench','effibench','mbpp']
DS_NAMES={'bigobench':'BigOBench','effibench':'EffiBench','mbpp':'MBPP'}
MODELS=['gemini-2.0-flash','gemini-2.5-flash','codestral-22b','starcoder2-15b']
if args.paper:MODELS=MODELS[:3]
NAMES={'gemini-2.0-flash':'Gemini-2.0-Flash','gemini-2.5-flash':'Gemini-2.5-Flash',
       'codestral-22b':'Codestral-22B','starcoder2-15b':'StarCoder2-15B','codellama-13b':'CodeLlama-13B'}
ENT_MODELS=[MODELS[0],MODELS[2]]
CONDITIONS=['Original','Syn-20%','Syn-40%','ISO']
STYLES={'Original':('#1f77b4','-'),'ISO':('#ff7f0e','--'),'Syn-20%':('#d62728',':'),'Syn-40%':('#9467bd','-.')}
if args.paper:
    STYLES={'Original':('0.0','-'),'ISO':('0.20','--'),'Syn-20%':('0.35',':'),'Syn-40%':('0.50','-.')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42})
report=json.loads((DATA/'summary.json').read_text());assert report['state']=='complete' and report['observations']==118400
entropy=pd.read_csv(DATA/'entropy_plot_records.csv');jsd=pd.read_csv(DATA/'jsd_plot_records.csv')
assert set(entropy.Dataset)==set(DS) and set(entropy.Condition)==set(CONDITIONS)
assert not entropy.duplicated(['Model','Dataset','Condition','RowIndex','CompletionIndex']).any()
assert not jsd.duplicated(['Model','Dataset','Condition','RowIndex']).any()
assert entropy.Entropy.between(0,10).all() and jsd.JSD.between(0,1).all()


def entropy_limits(ds):
    vals=entropy[(entropy.Model.isin(ENT_MODELS))&(entropy.Dataset==ds)].Entropy
    pad=max(.15,.08*(vals.max()-vals.min()))
    return max(0.,vals.min()-pad),vals.max()+pad


def draw_entropy(ax,model,ds,status,xlim):
    selected=entropy[(entropy.Model==model)&(entropy.Dataset==ds)]
    if status=='Pass':selected=selected[selected.Status=='Pass']
    grid=np.linspace(*xlim,600)
    for condition in CONDITIONS:
        vals=selected.loc[selected.Condition==condition,'Entropy'].to_numpy()
        color,linestyle=STYLES[condition]
        if len(vals)>=2 and np.std(vals)>1e-10:
            ax.plot(grid,gaussian_kde(vals,bw_method='scott')(grid),color=color,linestyle=linestyle,linewidth=1.35,label=condition)
        elif len(vals):ax.axvline(vals[0],color=color,linestyle=linestyle,label=condition+' (point mass)')
    ax.set(xlim=xlim,ylim=(0,None),xlabel='Shannon Entropy (bits)',ylabel='Density')
    ax.set_title('Working (Pass)' if status=='Pass' else 'Combined (All traced)',fontweight='bold')
    ax.legend(loc='upper left',framealpha=.93,borderpad=.4,handlelength=2.2)
    ax.tick_params(direction='out',length=3,width=.6)


def draw_jsd(ax,model,ds,leftmost):
    box_colors={'ISO':'#c7c7c7','Syn-20%':'#aeaeae','Syn-40%':'#999999'}
    for pos,condition in enumerate(CONDITIONS[1:],start=1):
        color=box_colors[condition]
        vals=jsd.loc[(jsd.Model==model)&(jsd.Dataset==ds)&(jsd.Condition==condition),'JSD']
        if len(vals):
            ax.boxplot([vals],positions=[pos],widths=.58,patch_artist=True,whis=1.5,showfliers=True,
                boxprops=dict(facecolor=color,edgecolor='#333333',linewidth=.7),medianprops=dict(color='black',linewidth=.8),
                whiskerprops=dict(color='#333333',linewidth=.7),capprops=dict(color='#333333',linewidth=.7),
                flierprops=dict(marker='.',markersize=2.4,markeredgewidth=0,markerfacecolor='#555555',alpha=.45))
        else:ax.text(pos,.45,'No eligible\npair',ha='center',va='center',fontsize=8,color='#555555')
    ax.set_xticks([1,2,3],CONDITIONS[1:])
    ax.set(xlim=(.4,3.6),ylim=(-.035,1.02),yticks=np.arange(0,1.01,.2))
    ax.set_title(NAMES[model],fontweight='bold',pad=9)
    ax.tick_params(direction='out',length=3,width=.6)
    if leftmost:ax.set_ylabel('JSD (Original vs. Condition)')
    else:ax.tick_params(labelleft=False)


fig5=plt.figure(figsize=(17.5,11))
outer=fig5.add_gridspec(3,2,left=.047,right=.99,bottom=.14,top=.98,hspace=.53,wspace=.20)
for row,ds in enumerate(DS):
    for col,model in enumerate(ENT_MODELS):
        nested=outer[row,col].subgridspec(1,2,wspace=.29)
        axes=[fig5.add_subplot(nested[0,j]) for j in range(2)]
        for ax,status in zip(axes,['Pass','All']):draw_entropy(ax,model,ds,status,entropy_limits(ds))
        boxes=[ax.get_position() for ax in axes]
        fig5.text((boxes[0].x0+boxes[1].x1)/2,boxes[0].y0-.064,
            f'({chr(97+row*2+col)}) {NAMES[model]}: {DS_NAMES[ds]}',ha='center',fontsize=12,fontfamily='DejaVu Serif')
fig5.text(.047,.017,
    'Figure 5. Dynamic opcode entropy across the full recovered retained cohorts and all five saved completions.\n'
    'Mean shared-test entropy per completion; passing replays and all nonempty uncensored traces. BigOBench uses public/private tests.\n'
    'Generated Python instructions only; test runners and native-library internals excluded. Trace coverage is exported separately.',
    fontsize=10,linespacing=1.4)


def make_fig6(models):
    fig=plt.figure(figsize=({3:12,4:15,5:18}[len(models)],10.8))
    grid=fig.add_gridspec(3,len(models),left=.07,right=.99,bottom=.14,top=.965,wspace=.07,hspace=.61)
    for row,ds in enumerate(DS):
        axes=[]
        for col,model in enumerate(models):
            ax=fig.add_subplot(grid[row,col]);axes.append(ax);draw_jsd(ax,model,ds,col==0)
        fig.text(.53,axes[0].get_position().y0-.073,f'({chr(97+row)}) {DS_NAMES[ds]}',ha='center',fontsize=13,fontfamily='DejaVu Serif')
    fig.text(.07,.017,
        'Figure 6. Dynamic opcode JSD across the full recovered retained cohorts and all five saved completions.\n'
        'Complete passing replays only. At each test, average normalized completion profiles; report mean JSD across matched tests.\n'
        'A pair requires a passing replay in both conditions. Coverage differs from the static, all-compilable figure.',
        fontsize=10,linespacing=1.4)
    return fig


fig6=make_fig6(MODELS)
exports=[(fig5,'Figure_5_dynamic_full'),(fig6,'Figure_6_dynamic_full')]
if not args.paper:exports.append((make_fig6(MODELS+['codellama-13b']),'Figure_6_dynamic_all_recovered_models'))
for fig,name in exports:
    fig.savefig(OUT/(name+'.png'),dpi=300 if args.paper else 160,facecolor='white');fig.savefig(OUT/(name+'.pdf'),facecolor='white')
with PdfPages(OUT/'Figures_5_and_6_dynamic_full.pdf') as pdf:pdf.savefig(fig5);pdf.savefig(fig6)
plt.close('all')

panels=OUT/'panels';panels.mkdir(exist_ok=True)
if args.paper:
    # Match the actual 130.5 mm manuscript text width, so labels remain legible
    # after LaTeX embeds the panels at 0.495/0.92 of that width.
    plt.rcParams.update({'font.size':7,'axes.titlesize':7.2,'axes.labelsize':7,
        'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5})
for ds in DS:
    for model in ENT_MODELS:
        fig,axes=plt.subplots(1,2,figsize=(2.54,1.96) if args.paper else (10,3.5))
        for ax,status in zip(axes,['Pass','All']):draw_entropy(ax,model,ds,status,entropy_limits(ds))
        if args.paper:
            for ax,title in zip(axes,['Working','Combined']):
                ax.get_legend().remove();ax.set_xlabel('');ax.set_title(title,fontweight='bold',pad=4)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                for line in ax.lines:line.set_linewidth(.9)
            axes[1].set_ylabel('')
            handles,labels=axes[0].get_legend_handles_labels()
            # Matplotlib fills columns; arrange entries to read in row order.
            legend_order=[0,2,1,3]
            fig.legend([handles[i] for i in legend_order],[labels[i] for i in legend_order],
                loc='lower center',bbox_to_anchor=(.52,-.005),ncol=2,
                frameon=False,handlelength=2.6,columnspacing=1.3,labelspacing=.3)
            fig.text(.55,.225,'Shannon entropy (bits)',ha='center',fontsize=7)
            fig.subplots_adjust(left=.17,right=.99,bottom=.36,top=.88,wspace=.53)
        else:fig.tight_layout()
        fig.savefig(panels/f'entropy_kde_{ds}_{model.replace("-","_").replace(".","")}.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,len(MODELS),figsize=(4.72,1.80) if args.paper else (15,3.3))
    for col,(ax,model) in enumerate(zip(axes,MODELS)):draw_jsd(ax,model,ds,col==0)
    if args.paper:
        axes[0].set_ylabel('JSD',fontsize=7)
        for ax in axes:ax.tick_params(axis='x',labelsize=6.5)
        fig.subplots_adjust(left=.09,right=.995,bottom=.19,top=.83,wspace=.10)
    else:fig.tight_layout(w_pad=.6)
    fig.savefig(panels/f'divergence_boxplot_{ds}.pdf');plt.close(fig)
summary=jsd.groupby(['Model','Dataset','Condition']).JSD.agg(N='size',Median='median',Q1=lambda v:v.quantile(.25),Q3=lambda v:v.quantile(.75),P90=lambda v:v.quantile(.9)).reset_index()
summary.to_csv(OUT/'jsd_summary.csv',index=False)
if args.paper:
    selected=jsd[(jsd.Condition=='ISO')&jsd.Model.isin(MODELS)]
    selected.groupby(['Model','Dataset']).JSD.agg(N='size',Median='median',P90=lambda x:x.quantile(.9),
        NearZeroPercent=lambda x:100*(x<=.01).mean()).reset_index().to_csv(OUT/'table5_dynamic_summary.csv',index=False)
(OUT/'method.json').write_text(json.dumps({**report,'figure_5_models':ENT_MODELS,'figure_6_models':MODELS,'condition_order':CONDITIONS,
    'extra_figure':'Paper layout shows the three models with ISO passing pairs on all three benchmarks; full-model exports and raw coverage remain in evidence/dynamic_opcode_full.' if args.paper else 'Additional Figure 6 includes recovered CodeLlama-13B; primary layout matches the paper.',
    'layout_source':'scripts/plot_corrected_opcode_figures.py','plotting':
    'Black-and-white vector PDFs with embedded fonts, distinct line styles, and panels sized for the manuscript with 6.5–7.2 pt labels. Original panel order, Scott KDE and boxplot settings; sample counts in CSV files and no decoder-only condition.' if args.paper else
    'Same panel sizes, order, spacing, condition styling, Scott KDE and boxplot settings. Sample counts stay in CSV files; no decoder-only condition.'},indent=2)+'\n')
print(OUT/'Figures_5_and_6_dynamic_full.pdf')
