"""Seven saved-data figures, explicit seed spread and actual online binning."""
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
ORDER=['vanilla','uniform','sbcl'];LABELS=['Vanilla Mixed','Uniform Attenuation','SBCL']
COLORS=['#3B3B3B','#956022','#26634C'];MARKERS=['o','s','^'];STYLES=['-','--','-.'];MANIFEST=[]

def style(ax):ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DDDDDD',lw=.6);ax.set_axisbelow(True)
def save(fig,name,title,alt,sources,scope='Exploratory validation · 5 paired fitted seeds'):
    fig.suptitle(title+'\n'+scope,fontsize=12);fig.canvas.draw();paths=[]
    for ext in ['png','pdf']:
        p=P.OUT/'figures'/f'{name}.{ext}';fig.savefig(p,dpi=320,facecolor='white');paths.append(p.name)
    MANIFEST.append({'name':name,'files':paths,'title':title,'alt_text':alt,'scope':scope,'source_files':sources,
        'source_sha256':{s:P.I.sha256(P.OUT/s) for s in sources},'size_inches':fig.get_size_inches().tolist(),
        'uncertainty':'Sample SD across5 fitted seeds, not query CI; all individual seed observations/trajectories shown where applicable.',
        'publisher':'General research review figure; venue requirements and human review pending.'})
    plt.close(fig)

def dots(ax,frame,metric,scale=1):
    for k,c in enumerate(ORDER):
        g=frame[frame.condition==c].sort_values('seed');v=g[metric].to_numpy()*scale
        for j,value in enumerate(v):ax.scatter(k+(j-2)*.045,value,c=COLORS[k],marker=['o','s','^','D','v'][j],s=28,zorder=3,alpha=.8)
        ax.errorbar(k,v.mean(),yerr=v.std(ddof=1),fmt=MARKERS[k],c='black',mfc='white',capsize=3,ms=7,zorder=4)
    ax.set_xticks(range(3),['Vanilla\nMixed','Uniform\nAttenuation','SBCL']);style(ax)

def online(ax,bins,metric,scale=100):
    for k,c in enumerate(ORDER):
        g=bins[bins.condition==c]
        for s,t in g.groupby('seed'):ax.plot(t.update_center,t[metric]*scale,c=COLORS[k],lw=.6,alpha=.25)
        stats=g.groupby('bin').agg(x=('update_center','mean'),mean=(metric,'mean'),sd=(metric,'std'))
        x=stats.x.to_numpy();m=stats['mean'].to_numpy()*scale;sd=stats.sd.to_numpy()*scale
        ax.plot(x,m,c=COLORS[k],ls=STYLES[k],lw=1.8,label=LABELS[k]);ax.fill_between(x,m-sd,m+sd,color=COLORS[k],alpha=.10)
    ax.set(xlabel='Optimizer update (nonoverlapping 50-update bins)',xlim=(0,1126));style(ax)

def main():
    P.registry();frame=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');assert len(frame)==15
    refs=pd.read_csv(P.OUT/'tables/contextual_reference_metrics.csv');bins=pd.read_csv(P.OUT/'tables/online_50update_bins_per_seed.csv')
    wins=pd.read_csv(P.OUT/'tables/query_win_loss_by_seed.csv');cal=P.read(P.OUT/'calibration.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.transparent':False})
    sources=['tables/per_seed_metrics_diagnostics.csv']
    fig,axes=plt.subplots(1,2,figsize=(9,4.8),layout='constrained')
    for ax,m,scale,label in [(axes[0],'top1_acc',100,'Validation Acc@1 (%)'),(axes[1],'mrr10',1,'Validation MRR@10')]:
        dots(ax,frame,m,scale);baseline=refs[refs.condition=='original_random'][m]
        ax.axhline(baseline.mean()*scale,c='#356A8A',ls=':',lw=1,label='Phase4 Original Random mean (context)');ax.set_ylabel(label)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=1,fontsize=8)
    save(fig,'fig01_validation_performance','Fixed-tuples loss interventions and validation retrieval','Each method shows all5 seeds and mean±sampleSD for Acc1/MRR; dotted original Random is a reused contextual reference, not a new loss-isolation control.',sources+['tables/contextual_reference_metrics.csv'])
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained')
    for ax,m,label in zip(axes,['hard_probability_mass','hard_fraction_per_tuple','hard_fraction_pooled'],['Absolute hard probability mass (%)','Mean per-tuple hard fraction (%)','Pooled hard / negative mass (%)']):
        online(ax,bins,m);ax.set(ylabel=label,ylim=(0,100))
    axes[2].axhline(50,c='#777777',ls=':',lw=1);axes[2].text(420,52,'Frozen target; not enforced online',fontsize=7)
    axes[0].legend(fontsize=8)
    save(fig,'fig02_online_hard_mass','Actual online hard-source allocation','Actual optimized dropout/BF16 forwards: absolute hard mass, mean per-tuple source fraction and pooled fraction are distinct. Thin lines show5 seeds, thick lines means, bands sampleSD; 50-update bins, final26. Horizontal50% is calibration reference, not ongoing constraint.',['tables/online_50update_bins_per_seed.csv'],scope='Actual training forwards · 5 seeds; bands = sample SD; fixed weights')
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained');online(ax,bins,'negative_probability_mass');ax.set(ylabel='Mean total negative probability mass (%)',ylim=(0,100));ax.legend(fontsize=9)
    target=cal['diagnostics']['sbcl']['negative_mass_mean']*100;ax.axhline(target,c='#356A8A',ls=':',lw=1)
    ax.text(30,target+2,'Frozen SBCL/Uniform calibration mean',fontsize=8,color='#356A8A')
    save(fig,'fig03_online_total_mass','Actual online total-negative allocation','Initialization mean-mass matching is compared with actual trajectories. Weights never adapt; p_negative is not a parameter-gradient norm. Nonoverlapping bins and five-seed SD are descriptive, not independent timepoint inference.',['tables/online_50update_bins_per_seed.csv','calibration.json'],scope='Actual training forwards · 5 seeds; bands = sample SD; fixed weights')
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),layout='constrained')
    for k,c in enumerate(ORDER):
        g=frame[frame.condition==c]
        for ax,x,y,scale in [(axes[0],'lexical_loss','top1_acc',100),(axes[1],'lexical_positive_negative_margin','margin_mean',1)]:
            ax.scatter(g[x],g[y]*scale,c=COLORS[k],marker=MARKERS[k],s=30,alpha=.7)
            ax.scatter(g[x].mean(),g[y].mean()*scale,c=COLORS[k],marker=MARKERS[k],s=100,edgecolor='black',label=LABELS[k])
    for j,c in enumerate(['original_random','restricted_random','hard25','hard100_shared']):
        g=refs[refs.condition==c]
        for ax,x,y,scale in [(axes[0],'lexical_loss','top1_acc',100),(axes[1],'lexical_positive_negative_margin','margin_mean',1)]:
            ax.scatter(g[x],g[y]*scale,c='#66737F',marker=['x','+','D','v'][j],s=18,alpha=.8)
            ax.scatter(g[x].mean(),g[y].mean()*scale,c='#66737F',marker=['x','+','D','v'][j],s=65,label='Phase4 '+c.replace('_',' '))
    axes[0].set(xlabel='Common UNWEIGHTED hard-panel loss',ylabel='Validation Acc@1 (%)')
    axes[1].set(xlabel='Common hard-panel positive−negative margin',ylabel='Mean full-index retrieval margin')
    for ax in axes:style(ax)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
    save(fig,'fig04_local_global','Local hard discrimination and global retrieval','Three direct fixed-tuple conditions and four clearly marked Phase4 contextual references; all seed points and larger means. Common panel losses use the original unweighted objective for every encoder.',sources+['tables/contextual_reference_metrics.csv'])
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained');dots(axes[0],frame,'margin_mean');axes[0].set_ylabel('Mean full-index retrieval margin')
    allmargins=pd.read_csv(P.OUT/'tables/validation_query_metrics.csv')
    for k,c in enumerate(ORDER):
        for seed in P.SEEDS:
            m=allmargins[(allmargins.condition==c)&(allmargins.seed==seed)].margin.sort_values().to_numpy()
            axes[1].step(m,np.arange(1,len(m)+1)/len(m),where='post',c=COLORS[k],ls=STYLES[k],lw=.8,alpha=.8)
    axes[1].axvline(0,c='#777777',ls=':',lw=1);axes[1].set(xlabel='Full-index margin: max relevant − max irrelevant',ylabel='Empirical CDF per fitted seed',ylim=(0,1));style(axes[1])
    axes[1].legend(handles=[Line2D([],[],c=COLORS[k],ls=STYLES[k],label=LABELS[k]) for k in range(3)],fontsize=8)
    save(fig,'fig05_retrieval_margins','Full-index margins across all validation queries','Left shows five seed mean margins and SD; right shows every seed ECDF over all1003 queries, without dropping tail values. Query/seed observations are dependent, not5015 independent replicates.',sources+['tables/validation_query_metrics.csv'])
    fig,axes=plt.subplots(1,2,figsize=(9,4.8),layout='constrained',sharey=True)
    primary=wins[wins.contrast.isin(['C1','C2'])];maximum=int(primary[['wins','losses']].to_numpy().max())+5
    for ax,cid,title in zip(axes,['C1','C2'],['SBCL − Vanilla Mixed','SBCL − Uniform Attenuation']):
        g=primary[primary.contrast==cid].sort_values('seed');x=np.arange(5)
        ax.bar(x-.18,g.wins,width=.35,color='#356A8A',edgecolor='#356A8A',linewidth=.5,label='Wins')
        ax.bar(x+.18,g.losses,width=.35,color='#956022',hatch='//',edgecolor='#444444',linewidth=.5,label='Losses')
        ax.set(title=title,xlabel='Paired seed',xticks=x,xticklabels=P.SEEDS,ylim=(0,maximum));style(ax)
    axes[0].set_ylabel('Validation queries');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=9)
    save(fig,'fig06_query_wins_losses','The two direct paired query comparisons','Every paired seed is shown; losses retained alongside wins. Both-correct/wrong and all query IDs remain in source tables.',['tables/query_win_loss_by_seed.csv'])
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for ax,m,label in zip(axes.ravel(),['same_intent_micro','different_intent_micro','similarity_gap_micro','inter_centroid_separation'],['Same-intent cosine (micro mean)','Different-intent cosine (micro mean)','Same − different cosine gap','Normalized inter-centroid separation']):
        dots(ax,frame,m);ax.set_ylabel(label)
    save(fig,'fig07_geometry','Representation geometry and similarity gaps','Exact native384D training-index pair-sum/centroid geometry, all5 fitted seed observations and sampleSD. Co-occurring geometry changes are descriptive, not causal mediation.',sources,scope='Training-index geometry · 5 paired fitted encoders')
    P.save(P.OUT/'figures/FIGURE_MANIFEST.json',{'figures':MANIFEST,'script_sha256':P.I.sha256(__file__),'dpi':320,'font':'DejaVu Sans','online_binning':'No overlap,50 updates per bin, final26; anchor-weighted masses and pooled ratios recalculated inside each bin'})
    qa=[];thumbs=[]
    for item in MANIFEST:
        path=P.OUT/'figures'/item['files'][0]
        with Image.open(path) as im:
            assert im.format=='PNG' and min(im.size)>=1400
            info=subprocess.run([shutil.which('pdfinfo'),str(path.with_suffix('.pdf'))],capture_output=True,text=True,check=True).stdout
            pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert pages==1
            qa.append({'name':item['name'],'pixels':list(im.size),'dpi':list(im.info.get('dpi',[])),'pdf_pages':pages})
            im=im.convert('RGB');im.thumbnail((760,420));canvas=Image.new('RGB',(790,460),'white');canvas.paste(im,((790-im.width)//2,10));ImageDraw.Draw(canvas).text((10,440),item['name'],fill='black');thumbs.append(canvas)
    contact=Image.new('RGB',(1580,460*4),'#EEEEEE')
    for i,im in enumerate(thumbs):contact.paste(im,((i%2)*790,(i//2)*460))
    contact.save(P.OUT/'local/figure_contact_sheet.png')
    P.save(P.OUT/'figures/export_qa.json',{'automated_checks':qa,'visual_review':'Agent PNG/PDF inspection pending; human scientific/venue review pending','native_pdfinfo':shutil.which('pdfinfo')})

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
