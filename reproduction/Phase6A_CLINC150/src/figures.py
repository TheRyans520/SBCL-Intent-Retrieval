"""Six source-linked scientific figures; measurements and uncertainty are explicit."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import adapter as P
C={'random':'#3B3B3B','lexical':'#8B4965','vanilla':'#956022','uniform':'#66528C','sbcl':'#26634C','frozen':'#356A8A','tfidf':'#65737D'}
M={'random':'o','lexical':'v','vanilla':'D','uniform':'P','sbcl':'^','frozen':'s','tfidf':'X'};META=[]

def style(ax):ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DDDDDD',lw=.6);ax.set_axisbelow(True)
def save(fig,name,title,scope,sources,caption):
    fig.suptitle(title+'\n'+scope,fontsize=12)
    for ext in ['png','pdf']:fig.savefig(P.OUT/'figures'/f'{name}.{ext}',dpi=320,facecolor='white')
    META.append({'figure':name,'caption_and_alt':caption,'scope':scope,'sources':{s:P.I.sha256(P.ROOT/s) for s in sources},'dpi':320,'inches':fig.get_size_inches().tolist()});plt.close(fig)

def main():
    P.registry();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42});test=pd.read_csv(P.OUT/'tables/test_per_seed_metrics.csv');val=pd.read_csv(P.OUT/'tables/val_per_seed_metrics.csv');methods=['tfidf','frozen']+P.METHODS
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,f,split in [(axes[0],val,'Validation'),(axes[1],test,'Test')]:
        f=f[f.population=='duplicate_excluded']
        for k,m in enumerate(methods):
            g=f[f.method==m];v=g.acc1.to_numpy()*100;ax.scatter(k+np.linspace(-.10,.10,len(v)),v,c=C[m],marker=M[m],s=28)
            if len(v)==5:ax.errorbar(k,v.mean(),yerr=v.std(ddof=1),fmt='o',mfc='white',c='black',ms=6,capsize=3)
        ax.set(xticks=range(7),xticklabels=['TFIDF','Frozen','Random','Lexical','Vanilla','Uniform','SBCL'],ylabel='Acc@1 (%)',title=split+' · overlap-excluded');ax.tick_params(axis='x',rotation=25);style(ax)
    save(fig,'fig01_clinc_global','CLINC150: all frozen configurations','Five fitted seeds; points + mean/sampleSD · deterministic baselines once',['Phase6A_CLINC150/tables/val_per_seed_metrics.csv','Phase6A_CLINC150/tables/test_per_seed_metrics.csv'],'Validation2997 and test4498 separate. All five trained seeds shown; Frozen/TFIDF have one outcome and no inventedSD. No method selection.')
    stats=P.read(P.OUT/'STATISTICAL_RESULTS.json')['comparisons'];main=[s for s in stats if s['scope']=='primary'];fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    for k,r in enumerate(main):
        v=list(r['per_seed_differences_pp'].values());mean=r['mean_difference_pp'];lo,hi=r['ci95_unadjusted_pp'];ax.scatter(v,k+np.linspace(-.10,.10,5),c=C[r['left']],marker=M[r['left']],s=25);ax.errorbar(mean,k,xerr=[[mean-lo],[hi-mean]],fmt='D',mfc='white',c='black',capsize=4)
        ax.text(.99,1-(k+.4)/3,f"Holm p={r['holm_adjusted_p_three_primary']:.4g}",ha='right',transform=ax.transAxes,fontsize=9)
    ax.axvline(0,c='#777777',ls=':',lw=1);ax.set(yticks=range(3),yticklabels=['Lexical − Random','SBCL − Vanilla','SBCL − Uniform'],xlabel='Test Acc@1 paired difference (pp)');ax.invert_yaxis();style(ax)
    save(fig,'fig02_primary_contrasts','CLINC150: three prespecified primary contrasts','Test4498 · raw five-seed differences; mean ± unadjusted query95%CI',['Phase6A_CLINC150/STATISTICAL_RESULTS.json'],'Percentile intervals retain five paired models per query; 10000draws and Holm3p. CI is query-conditional, not a training-seed population interval or seedSD. Includes null/adverse effects unchanged.')
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained');f=test[(test.population=='duplicate_excluded')&test.method.isin(P.METHODS)]
    for m,g in f.groupby('method'):
        for ax,x,y in [(axes[0],'lexical_panel_loss','acc1'),(axes[1],'lexical_panel_margin','retrieval_margin_mean')]:
            scale=100 if y=='acc1' else 1;ax.scatter(g[x],g[y]*scale,c=C[m],marker=M[m],s=28,alpha=.8);ax.scatter(g[x].mean(),g[y].mean()*scale,c=C[m],marker=M[m],s=90,edgecolors='black',label=P.LABELS[m])
    axes[0].set(xlabel='Common UNWEIGHTED hard-panel loss',ylabel='Test Acc@1 (%)');axes[1].set(xlabel='Common hard-panel margin',ylabel='Full-index retrieval margin')
    for ax in axes:style(ax)
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
    save(fig,'fig03_local_global','CLINC150: local–global trade-offs','Test4498 · fixed common candidate tuples · five seeds / larger method means',['Phase6A_CLINC150/tables/test_per_seed_metrics.csv'],'Loss always original unweighted InfoNCE; shared lexical diagnostic is constructed and not all natural difficult queries. No fitted regression or causal mediation claim.')
    samp=pd.read_csv(P.OUT/'tables/training_sampling_diagnostics.csv');bh=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m01_hardness_per_seed.csv');bd=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m02_intent_sampling.csv');fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    for k,(arm,m) in enumerate([('random','random'),('lexical','lexical'),('mixed','vanilla')]):
        for dataset,offset,marker in [('Banking77',-.12,'o'),('CLINC150',.12,'s')]:
            if dataset=='Banking77':vals=[bh[(bh.arm==arm)&(bh.metric=='semantic_similarity')]['mean'].to_numpy(),bd[bd.arm==arm].groupby('seed').normalized_entropy.mean().to_numpy()]
            else:g=samp[samp.sampling==arm];vals=[g.negative_cosine_mean.to_numpy(),g.anchor_intent_normalized_entropy_mean.to_numpy()]
            for ax,v in zip(axes,vals):ax.scatter(k+offset+np.linspace(-.04,.04,5),v,c=C[m],marker=marker,s=22,label=dataset if k==0 else None);ax.errorbar(k+offset,v.mean(),yerr=v.std(ddof=1),fmt=marker,mfc='white',c=C[m],capsize=3)
    for ax in axes:ax.set(xticks=range(3),xticklabels=['Random','Lexical','Mixed']);style(ax)
    axes[0].set(ylabel='Frozen negative cosine (mean)',ylim=(0,max(.6,float(samp.negative_cosine_mean.max()+.1))));axes[1].set(ylabel='Anchor-intent entropy / log(K−1)',ylim=(0,1.02));axes[0].legend(fontsize=8)
    save(fig,'fig04_dataset_sampling','Observable dataset-level sampling differences','Training tuples only · five seeds, means/sampleSD · K=77 versus150',['Phase6A_CLINC150/tables/training_sampling_diagnostics.csv','Phase3_Analysis/tables/m01_hardness_per_seed.csv','Phase3_Analysis/tables/m02_intent_sampling.csv'],'Entropy aggregates negatives by anchor intent before normalizing by log(K−1), matching historical aggregation. Support/index sizes and original mixed RNG differ; not matched causal hardness/diversity interventions. Per-anchor8draw entropy is separately tabulated and not substituted here.')
    bins=pd.read_csv(P.OUT/'tables/online_50update_bins.csv');fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for m in ['vanilla','uniform','sbcl']:
        g=bins[bins.method==m]
        for ax,key in [(axes[0],'hard_fraction_pooled'),(axes[1],'negative_mass')]:
            for s,v in g.groupby('seed'):ax.plot(v.update_mean,v[key]*100,c=C[m],alpha=.15,lw=.6)
            a=g.groupby('bin').agg(x=('update_mean','mean'),mean=(key,'mean'),sd=(key,'std'));x=a.x.to_numpy();mean=a['mean'].to_numpy()*100;sd=a.sd.to_numpy()*100;ax.plot(x,mean,c=C[m],marker=M[m],markevery=7,ms=4,label=P.LABELS[m]);ax.fill_between(x,mean-sd,mean+sd,color=C[m],alpha=.1)
    axes[0].axhline(50,c='#777777',ls=':',lw=1);axes[0].set(ylabel='Pooled hard / negative mass (%)',ylim=(0,100));axes[1].set(ylabel='Mean total negative probability (%)',ylim=(0,100));axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Optimizer update (nonoverlapping50-update bins)');style(ax)
    save(fig,'fig05_online_allocation','CLINC150: actual optimized-forward allocation','Fixed calibrated weights · thin seed lines; mean ± five-seed sampleSD',['Phase6A_CLINC150/tables/online_50update_bins.csv'],'Source fractions are ratios of anchor-weighted mass sums inside each bin, not mean tuple ratios. Final bin26updates; source50reference is frozen calibration target, not enforced online. These are probabilities, not model parameter-gradient shares.')
    cal=P.read(P.OUT/'calibration.json');bank=P.read(P.ROOT/'Phase5_Experiments/calibration.json');glob={r['method']:r for r in P.read(P.OUT/'online_global_summary.json')};bg=pd.read_csv(P.ROOT/'Phase5_Experiments/tables/online_global_mass_by_condition_scope.csv');bs=bg[(bg.condition=='sbcl')&(bg.scope=='all')].iloc[0];fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    for j,(dataset,obj,col,marker) in enumerate([('Banking77',bank,'#356A8A','o'),('CLINC150',cal,'#26634C','s')]):
        wh=obj['weights']['sbcl'][0];axes[0].scatter(j,wh,c=col,marker=marker,s=70);axes[0].annotate(f'{wh:.7f}',(j,wh),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        vals=[.5,obj['diagnostics']['sbcl']['hard_fraction_per_tuple_mean'],float(bs.pooled_hard_fraction_all5seeds) if j==0 else glob['sbcl']['pooled_hard_fraction'],float(bs.mean_per_tuple_hard_fraction_all5seeds) if j==0 else glob['sbcl']['mean_tuple_fraction']]
        axes[1].plot(np.arange(4)+(j-.5)*.08,np.array(vals)*100,c=col,marker=marker,ls='',label=dataset)
    axes[0].set(xticks=[0,1],xticklabels=['Banking77','CLINC150'],ylabel='Training-only calibrated hard weight (log scale)',yscale='log');axes[1].set(xticks=range(4),xticklabels=['Init pooled','Init tuple mean','Online pooled','Online tuple mean'],ylabel='SBCL hard-source fraction (%)',ylim=(0,100));axes[1].tick_params(axis='x',rotation=20);axes[1].legend(fontsize=8)
    for ax in axes:style(ax)
    save(fig,'fig06_calibration_drift','Procedure transfer, dataset-specific calibration','Frozen training-only calibration versus actual online aggregation',['Phase6A_CLINC150/calibration.json','Phase5_Experiments/calibration.json','Phase6A_CLINC150/online_global_summary.json','Phase5_Experiments/tables/online_global_mass_by_condition_scope.csv'],'Weights recalibrated rather than transferred. Exact all-seed pooled values have no seedSD whisker. Initial pooled50 does not imply tuple mean50; online mode/representation/aggregation differ, no claim drift causes performance. wh+wr2,positive1; source ratio remains fixed.')
    P.save(P.OUT/'figures/FIGURE_MANIFEST.json',{'figures':META,'source_sha256':P.I.sha256(__file__),'human_scientific_review':'pending','venue_specific_requirements':'not specified; general review exports, no compliance claim'})
    contact=Image.new('RGB',(1580,1560),'#EEEEEE')
    for k,m in enumerate(META):
        with Image.open(P.OUT/'figures'/(m['figure']+'.png')) as im:
            x=im.convert('RGB');x.thumbnail((760,480));tile=Image.new('RGB',(790,520),'white');tile.paste(x,((790-x.width)//2,10));ImageDraw.Draw(tile).text((10,500),m['figure'],fill='black');contact.paste(tile,((k%2)*790,(k//2)*520))
    contact.save(P.OUT/'local/figure_contact_sheet.png')

if __name__=='__main__':main()
