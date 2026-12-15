"""Five validation-only scientific figures, with raw seeds and explicit uncertainty."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import adapter as P
COL={'adaptive30':'#27684B','adaptive50':'#356A8A','dynamic_uniform':'#66528C','fixed':'#526B31','vanilla':'#956022','original_random':'#333333','restricted_random':'#66737D','hard25':'#8B4965'}
MARK={'adaptive30':'^','adaptive50':'s','dynamic_uniform':'P','fixed':'D','vanilla':'v','original_random':'o','restricted_random':'X','hard25':'*'};META=[]
def style(ax):ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DDDDDD',lw=.6);ax.set_axisbelow(True)
def save(fig,name,title,scope,sources,caption):
    fig.suptitle(title+'\n'+scope,fontsize=12)
    for ext in ['png','pdf']:fig.savefig(P.OUT/'figures'/f'{name}.{ext}',dpi=320,facecolor='white')
    META.append({'figure':name,'caption_and_alt':caption,'scope':scope,'sources':{s:P.I.sha256(P.OUT/s) for s in sources},'dpi':320,'inches':fig.get_size_inches().tolist()});plt.close(fig)
def main():
    P.registry();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42});f=pd.read_csv(P.OUT/'tables/all_context_per_seed_metrics.csv');methods=['original_random','restricted_random','hard25','vanilla','fixed',*P.CONDITIONS]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,key,factor in [(axes[0],'top1_acc',100),(axes[1],'mrr10',1)]:
        for j,m in enumerate(methods):
            v=f[f.condition==m][key].to_numpy()*factor;ax.scatter(j+np.linspace(-.10,.10,5),v,c=COL[m],marker=MARK[m],s=25);ax.errorbar(j,v.mean(),yerr=v.std(ddof=1),fmt='o',mfc='white',c='black',capsize=3,ms=6)
        ax.set(xticks=range(8),xticklabels=['Original R','Restricted R','Hard25','Vanilla','Fixed','Adapt30','Adapt50','Dyn Uniform'],ylabel='Validation Acc@1 (%)' if factor==100 else 'Validation MRR@10');ax.tick_params(axis='x',rotation=35);style(ax)
    save(fig,'fig01_validation','Adaptive allocation: complete validation comparison','Explored Banking77validation1003 · five raw seeds + mean/sampleSD',['tables/all_context_per_seed_metrics.csv'],'15newfits plus25reusedcontextualfits; all8conditions×5 displayed. Source/comparator provenance distinct; none are test outcomes or independent confirmation.')
    stats=P.read(P.OUT/'STATISTICAL_RESULTS.json')['comparisons'];fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    for j,r in enumerate(stats):
        x=r['mean_difference_pp'];lo,hi=r['ci95_unadjusted_pp'];ax.scatter(list(r['per_seed_differences_pp'].values()),j+np.linspace(-.1,.1,5),c=COL[r['left']],marker=MARK[r['left']],s=28);ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='D',c='black',mfc='white',capsize=4);ax.text(.99,1-(j+.4)/4,f"Holm p={r['holm_adjusted_p_four_primary']:.4g}",ha='right',transform=ax.transAxes,fontsize=9)
    ax.axvline(0,c='#777777',ls=':',lw=1);ax.set(yticks=range(4),yticklabels=['Adapt30 − Fixed','Adapt50 − Fixed','Adapt30 − DynUniform','Adapt50 − DynUniform'],xlabel='Validation Acc@1 paired difference (pp)');ax.invert_yaxis();style(ax)
    save(fig,'fig02_primary_contrasts','Four prespecified paired contrasts','Explored validation · raw seed effects; mean ± unadjusted query95%CI',['STATISTICAL_RESULTS.json'],'10000query draws keep5pairedfits together; Holm4p. QueryCIs are not seedSD/population-of-training-seeds intervals. Allnull/adverseeffects retained; no equivalence claim.')
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for m in ['original_random','vanilla','fixed',*P.CONDITIONS]:
        g=f[f.condition==m]
        for ax,x,y,factor in [(axes[0],'lexical_loss','top1_acc',100),(axes[1],'lexical_positive_negative_margin','margin_mean',1)]:
            ax.scatter(g[x],g[y]*factor,c=COL[m],marker=MARK[m],s=25,alpha=.8);ax.scatter(g[x].mean(),g[y].mean()*factor,c=COL[m],marker=MARK[m],s=90,edgecolors='black',label=P.LABELS[m])
    axes[0].set(xlabel='Common UNWEIGHTED hard-panel loss',ylabel='Validation Acc@1 (%)');axes[1].set(xlabel='Common hard-panel margin',ylabel='Full-index retrieval margin')
    for ax in axes:style(ax)
    h,l=axes[1].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,fontsize=8)
    save(fig,'fig03_local_global','Local discrimination versus global retrieval','Same frozen common validation panels · raw five seeds / larger means',['tables/all_context_per_seed_metrics.csv'],'Shared candidates and originalunweightedloss, not the adaptive training objective. Constructed panels do not represent all naturally hard queries. No regression/causal mediation claim.')
    b=pd.read_csv(P.OUT/'tables/online_50update_bins.csv');fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for m in P.CONDITIONS:
        g=b[b.condition==m]
        for ax,key in [(axes[0],'hard_fraction_pooled'),(axes[1],'negative_mass')]:
            a=g.groupby('bin').agg(x=('update_mean','mean'),mean=(key,'mean'),sd=(key,'std'));x=a.x.to_numpy();y=a['mean'].to_numpy()*100;s=a.sd.to_numpy()*100;ax.plot(x,y,c=COL[m],marker=MARK[m],markevery=4,ms=4,label=P.LABELS[m]);ax.fill_between(x,y-s,y+s,color=COL[m],alpha=.12)
    axes[0].set(ylabel='Hard / negative probability mass (%)',ylim=(0,100));axes[1].set(ylabel='Mean total negative probability (%)',ylim=(0,100));axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Update (nonoverlapping50-update bins)');style(ax)
    save(fig,'fig04_online_allocation','Target achievement and realized negative mass','Actual optimizedforward · mean ± five-seed sampleSD',['tables/online_50update_bins.csv','ONLINE_GLOBAL_SUMMARY.json'],'Adaptive30/50 maintain per-tupletargets, hence pooledtargets. Realized masses may differ across trajectories despite within-forward matching. Finalbin26updates; bands are seedSD, not tuple/queryCI. Probabilities not parameter-gradient shares.')
    hist=pd.read_csv(P.OUT/'tables/dynamic_weight_histograms.csv');fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for source,ax in zip(['hard','random'],axes):
        for m in P.CONDITIONS:
            g=hist[(hist.condition==m)&(hist.source==source)&hist.log_lower.notna()&hist.log_upper.notna()];ax.stairs(g['count']/g['count'].sum(),np.r_[g.log_lower.to_numpy(),g.log_upper.iloc[-1]],color=COL[m],label=P.LABELS[m])
        nonzero=hist[(hist.source==source)&(hist['count']>0)&hist.log_lower.notna()&hist.log_upper.notna()];ax.set(xlabel='Natural log(dynamic '+source+' weight)',ylabel='Fraction of actual training tuples',title=source.capitalize(),xlim=(nonzero.log_lower.min()-1,nonzero.log_upper.max()+1));style(ax)
    axes[1].legend(fontsize=8)
    save(fig,'fig05_weight_distributions','Dynamic source weights over actual training','All5seeds×18000tuples per condition · fixed unit-width logbins',['tables/dynamic_weight_histograms.csv','tables/online_scopes_per_seed.csv'],'No imposed sumweights2 or clipping. Histbin counts, not averaged updatequantiles; under/overflow explicitly tabulated and verifiedzero. Weight extremes differ from gradient contributions; n90000tuples is not n90000independent modelreplicates.')
    P.save(P.OUT/'figures/FIGURE_MANIFEST.json',{'figures':META,'source_sha256':P.I.sha256(__file__),'venue':'General scientific review, requirements unspecified; no compliance claim','human_scientific_review':'pending'})
    contact=Image.new('RGB',(1580,1560),'#EEEEEE')
    for k,m in enumerate(META):
        with Image.open(P.OUT/'figures'/(m['figure']+'.png')) as im:
            x=im.convert('RGB');x.thumbnail((760,480));tile=Image.new('RGB',(790,520),'white');tile.paste(x,((790-x.width)//2,10));ImageDraw.Draw(tile).text((10,500),m['figure'],fill='black');contact.paste(tile,((k%2)*790,(k//2)*520))
    contact.save(P.OUT/'local/figure_contact_sheet.png')
if __name__=='__main__':main()
