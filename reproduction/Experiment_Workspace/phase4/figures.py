"""Seven general research figures from saved Phase4 tables; no interpolation."""
import math
import re
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image,ImageDraw
from threadpoolctl import threadpool_limits
import analysis_shared as A
P=A.P

ORDER=list(P.CONDITIONS)
SHORT=['Original\nRandom','Restricted\nRandom (h=0)','Hard25\n(h=1)','Hard50\n(h=2)','Hard100\nShared (h=4)','Hard100\nLegacy (h=4)']
COLORS=['#3B3B3B','#356A8A','#26634C','#956022','#8B4965','#66528C']
MARKERS=['o','s','^','D','v','P'];SEEDMARK=['o','s','^','D','v']
SOURCE={};MANIFEST=[]

def style(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DDDDDD',lw=.6);ax.set_axisbelow(True)

def save(fig,name,title,alt,sources):
    subtitle='Exploratory validation · 5 paired fitted seeds'
    if name=='fig03_count_probability_mass':subtitle='Training-tuple representation snapshots · 5 paired seeds'
    if name=='fig07_diversity_feasibility':subtitle='Training-only feasibility · 5 seeds × 2 epochs; no fitting'
    fig.suptitle(title+'\n'+subtitle,fontsize=12)
    fig.canvas.draw();w,h=fig.get_size_inches();paths=[]
    for ext in ['png','pdf']:
        path=P.OUT/'figures'/f'{name}.{ext}';fig.savefig(path,dpi=320,facecolor='white');paths.append(path.name)
    MANIFEST.append({'name':name,'files':paths,'title':title,'alt_text':alt,'source_tables':sources,
        'source_sha256':{s:P.I.sha256(P.OUT/s) for s in sources},'size_inches':[float(w),float(h)],
        'uncertainty':'Five paired seed observations; error bars, where present, are sample SD, not CI.',
        'smoothing':'none','publisher':'General research draft; venue-specific requirements pending human review.'})
    plt.close(fig)

def dots(ax,frame,metric,scale=1,labels=SHORT):
    for k,condition in enumerate(ORDER):
        g=frame[frame.condition==condition].set_index('seed').loc[P.SEEDS];v=g[metric].to_numpy()*scale
        for j,value in enumerate(v):ax.scatter(k+(j-2)*.045,value,c=COLORS[k],marker=SEEDMARK[j],s=25,zorder=3,alpha=.8)
        ax.errorbar(k,v.mean(),yerr=v.std(ddof=1),fmt=MARKERS[k],c='black',mfc='white',capsize=3,ms=7,zorder=4)
    ax.set_xticks(range(6),labels,fontsize=8);style(ax)

def main():
    P.registry();frame=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');assert len(frame)==30
    snap=pd.read_csv(P.OUT/'tables/snapshot_mass_per_seed.csv');wins=pd.read_csv(P.OUT/'tables/query_win_loss_by_seed.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.transparent':False})
    sources=['tables/per_seed_metrics_diagnostics.csv']
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');dots(ax,frame,'top1_acc',100);ax.set_ylabel('Validation Acc@1 (%)')
    ax.set_ylim(min(90.,frame.top1_acc.min()*100-1),max(94.,frame.top1_acc.max()*100+1));ax.set_xlabel('Observed dose cells; Original Random and Torch-policy control shown separately')
    ax.text(.02,.02,'Points: seeds; open symbol ± sample SD. No fitted dose curve.',transform=ax.transAxes,fontsize=8)
    save(fig,'fig01_dose_accuracy','Hard-count dose and validation retrieval','Acc@1 at each observed dose plus original Random and legacy Torch controls; all seeds and SD are visible.',sources)
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');dots(ax,frame,'lexical_loss');ax.set_ylabel('Common hard-panel InfoNCE loss');ax.set_ylim(bottom=0)
    save(fig,'fig02_dose_hard_panel','Local discrimination on the fixed hard panel','Hard-panel loss uses exactly the same 1003 validation tuples across all encoders; lower is better.',sources)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained',sharey=True)
    for ax,snapshot in zip(axes,['initial','final']):
        for k,condition in enumerate(ORDER[1:5],1):
            g=snap[(snap.condition==condition)&(snap.snapshot==snapshot)];x=P.CONDITIONS[condition]['h']/4*100
            for j,r in enumerate(g.sort_values('seed').itertuples()):
                ax.scatter(x-1,r.hard_mass_fraction_per_tuple_mean*100,marker='o',s=23,c=COLORS[k],alpha=.75)
                ax.scatter(x+1,r.hard_mass_fraction_pooled*100,marker='s',s=23,c=COLORS[k],alpha=.75)
        ax.plot([0,100],[0,100],ls='--',c='#777777',lw=1);ax.set(xlabel='Hard source count (%)',title=snapshot.capitalize(),xticks=[0,25,50,100],xlim=(-5,105),ylim=(-3,103));style(ax)
    axes[0].set_ylabel('Hard source fraction of negative mass (%)')
    axes[1].legend(handles=[Line2D([],[],marker='o',ls='',c='#444444',label='Mean per-tuple fraction'),Line2D([],[],marker='s',ls='',c='#444444',label='Ratio of pooled masses')],fontsize=8,loc='lower right')
    save(fig,'fig03_count_probability_mass','Negative counts and snapshot probability mass','Initial and final source mass fractions distinguish mean tuple fractions from pooled mass ratios; dashed line is equal allocation. These are snapshots, not step gradients.',['tables/snapshot_mass_per_seed.csv'])
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
    for k,c in enumerate(ORDER):
        g=frame[frame.condition==c];axes[0].scatter(g.lexical_loss,g.margin_mean,c=COLORS[k],marker=MARKERS[k],s=32,alpha=.7)
        axes[0].scatter(g.lexical_loss.mean(),g.margin_mean.mean(),c=COLORS[k],marker=MARKERS[k],s=100,edgecolor='black',label=P.CONDITIONS[c]['label'])
    axes[0].set(xlabel='Common hard-panel loss (lower is better)',ylabel='Mean full-index retrieval margin');style(axes[0]);axes[0].legend(fontsize=7)
    for k,c in enumerate(ORDER):
        g=frame[frame.condition==c];axes[1].scatter(g.lexical_positive_negative_margin,g.top1_acc*100,c=COLORS[k],marker=MARKERS[k],s=32)
    axes[1].set(xlabel='Common hard-panel positive−negative margin',ylabel='Validation Acc@1 (%)');style(axes[1])
    save(fig,'fig04_local_global','Local discrimination and global retrieval','Per-seed local hard-panel loss or margin is plotted against global retrieval margin or Acc@1. Associations across interventions do not establish a geometry-mediated cause.',sources)
    fig,axes=plt.subplots(1,3,figsize=(10,4.6),layout='constrained',sharey=True)
    for ax,cid,title in zip(axes,['C1','C2','C3'],['Hard25 − Restricted','Restricted − Original','Shared − Legacy']):
        g=wins[wins.contrast==cid].sort_values('seed');x=np.arange(5)
        ax.bar(x-.18,g.wins,width=.35,color='#356A8A',label='Wins',edgecolor='#356A8A',linewidth=.5)
        ax.bar(x+.18,g.losses,width=.35,color='#956022',label='Losses',hatch='//',edgecolor='#444444',linewidth=.5)
        ax.set(title=title,xlabel='Paired seed',xticks=x,xticklabels=P.SEEDS,ylim=(0,max(1,wins[['wins','losses']].to_numpy().max()+5)));style(ax)
    axes[0].set_ylabel('Validation queries');axes[0].legend(fontsize=8)
    save(fig,'fig05_query_wins_losses','Prespecified paired query transitions','Wins and losses for each primary contrast and each paired seed. Both-correct and both-wrong counts remain in source tables.',['tables/query_win_loss_by_seed.csv'])
    fig,axes=plt.subplots(1,2,figsize=(9,4.8),layout='constrained')
    for j,s in enumerate(P.SEEDS):
        subset=frame[frame.seed==s].set_index('condition');vals=subset.loc[['hard100_shared','hard100_legacy'],'top1_acc']*100
        axes[0].plot([0,1],vals,color='#777777',lw=1);axes[0].scatter([0,1],vals,c=[COLORS[4],COLORS[5]],marker=SEEDMARK[j],s=40,label=f'seed {s}')
        original=subset.loc['original_random','top1_acc'];d=(subset.loc[['hard100_shared','hard100_legacy'],'top1_acc']-original)*100
        axes[1].plot([0,1],d,color='#777777',lw=1);axes[1].scatter([0,1],d,c=[COLORS[4],COLORS[5]],marker=SEEDMARK[j],s=40)
    for ax in axes:ax.set_xticks([0,1],['Shared Torch s','Legacy Torch s+1']);ax.set_xlim(-.25,1.25);style(ax)
    axes[0].set_ylabel('Validation Acc@1 (%)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,fontsize=8)
    axes[1].set_ylabel('Hard100 − paired Original Random (pp)');axes[1].axhline(0,c='#777777',ls='--',lw=1)
    save(fig,'fig06_torch_sensitivity','Torch policy with identical actual tuples','Each line joins a paired seed at shared and legacy Torch policies. Left shows accuracy; right shows each lexical endpoint minus the same original Random control.',sources)
    feasibility=P.read(P.OUT/'diversity_feasibility.json');intents=pd.read_csv(P.OUT/'tables/diversity_feasibility_by_intent.csv').sort_values(['feasible_rate','intent'])
    distributions=pd.read_csv(P.OUT/'tables/diversity_distribution_checks.csv');fig,axes=plt.subplots(1,3,figsize=(11,4.8),layout='constrained')
    axes[0].scatter(np.arange(77),intents.feasible_rate*100,c='#356A8A',s=15);axes[0].axhline(feasibility['feasible_intervention_rate']*100,c='#444444',ls='--',lw=1)
    axes[0].set(xlabel='All 77 intents (sorted by feasible rate)',ylabel='Tuples with strict label gain (%)',ylim=(0,100));style(axes[0])
    b=[feasibility['baseline_distinct_intents_mean'],feasibility['alternative_distinct_intents_mean']]
    axes[1].bar([0,1],b,color=['#777777','#356A8A'],width=.6);axes[1].set(xticks=[0,1],xticklabels=['Baseline','Alternative'],ylabel='Mean distinct negative intents',ylim=(0,4));style(axes[1])
    for i,scope in enumerate(['all','changed']):
        d=distributions[(distributions.scope==scope)&(distributions.metric=='semantic')].iloc[0]
        axes[2].scatter(i-.07,abs(d.mean_change),marker='o',c='#356A8A',s=45,label='|Mean cosine change|' if i==0 else None)
        axes[2].scatter(i+.07,d.wasserstein_1,marker='s',c='#956022',s=45,label='Cosine Wasserstein-1' if i==0 else None)
    axes[2].axhline(.005,c='#444444',ls='--',label='Predeclared tolerance');axes[2].set(xticks=[0,1],xticklabels=['All tuples','Changed only'],ylabel='Continuous semantic discrepancy',ylim=(0,max(.006,distributions[distributions.metric=='semantic'].wasserstein_1.max()*1.2)));style(axes[2]);axes[2].legend(fontsize=7)
    save(fig,'fig07_diversity_feasibility','Diversity feasibility and the matching limit','All 77 intents, mean diversity gains, and semantic discrepancies for all versus changed tuples. Exact decile quotas hold, but changed-only continuous matching fails the predeclared tolerance. No diversity-aware training was run.',['tables/diversity_feasibility_by_intent.csv','tables/diversity_distribution_checks.csv','diversity_feasibility.json'])
    P.save(P.OUT/'figures/FIGURE_MANIFEST.json',{'figures':MANIFEST,'script_sha256':P.I.sha256(__file__),'font':'DejaVu Sans','dpi':320,'replicate_unit':'five paired fitted seeds; tuple feasibility is descriptive census over90000 tuples, not90000 independent replicates'})
    qa=[];thumbs=[]
    for item in MANIFEST:
        path=P.OUT/'figures'/item['files'][0]
        with Image.open(path) as im:
            assert im.format=='PNG' and min(im.size)>=1300
            pdfinfo=shutil.which('pdfinfo');assert pdfinfo,'Poppler pdfinfo required for PDF export QA'
            info=subprocess.run([pdfinfo,str(path.with_suffix('.pdf'))],capture_output=True,text=True,check=True).stdout
            pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert pages==1
            qa.append({'name':item['name'],'pixels':list(im.size),'dpi':list(im.info.get('dpi',[])),'pdf_pages':pages,'pdfinfo_executable':pdfinfo})
            im=im.convert('RGB');im.thumbnail((760,360));canvas=Image.new('RGB',(790,400),'white');canvas.paste(im,((790-im.width)//2,15));ImageDraw.Draw(canvas).text((10,380),item['name'],fill='black');thumbs.append(canvas)
    contact=Image.new('RGB',(1580,400*4),'#EEEEEE')
    for i,im in enumerate(thumbs):contact.paste(im,((i%2)*790,(i//2)*400))
    contact.save(P.OUT/'local/figure_contact_sheet.png');P.save(P.OUT/'figures/export_qa.json',{'automated_checks':qa,'visual_review':'pending agent inspection; human scientific/venue review pending','cropping':'No tight bbox; constrained layout; exact declared canvas size.'})

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
