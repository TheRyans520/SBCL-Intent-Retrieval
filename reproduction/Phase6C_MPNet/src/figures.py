"""Four source-bound research figures; raw seeds, scoped SD/CI, no selection."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import adapter as P

COLORS={'random':'#0072B2','lexical':'#D55E00','vanilla':'#6B6B6B','uniform':'#8E6C9F','sbcl':'#008367','frozen':'#272727'}
MARKERS={'random':'o','lexical':'^','vanilla':'s','uniform':'D','sbcl':'P','frozen':'X'}
SHORT={'random':'Original\nRandom','lexical':'Lexical\nHard','vanilla':'Vanilla\nMixed','uniform':'Uniform','sbcl':'Fixed\nSBCL','frozen':'Frozen\nMPNet'}
CAPTIONS={
'01_performance':'MPNet validation1003 and primary duplicate-excluded test3073. Small points are all five paired fitted seeds; large symbols and whiskers are mean±sample SD across fitted seeds, not CIs. Frozen MPNet is one pretrained system with no SD. Same accuracy scale across panels; the point axis is cropped to observed performance context, not a bar baseline. Official test was already used in earlier phases. Full3080 results and Acc@3/5/MRR@10 are retained in tables.',
'02_encoder_effects':'Corresponding primary test Acc@1 effects on3073 queries, in percentage points. Symbols and horizontal whiskers are paired-query mean effects and unadjusted95% percentile bootstrap CIs, conditional on five fitted model pairs retained together. MiniLM C1 is the preserved historical secondary overlap-excluded result with Lexical Torch s+1 vs Random s; MPNet uses shared s. MiniLM C2/C3 have its original Holm2 p-values, MPNet has Holm3; exact p-values appear in cross_encoder_effects.csv. The CIs are not multiplicity adjusted or seed-population intervals. Effects differ descriptively; no interaction test or architecture-only cause is claimed.',
'03_local_global':'All25 MPNet fits on primary3073 test queries. Small points show all five seeds per condition and large matching symbols show condition means. The left panel contrasts common unweighted hard-panel loss with full-index Acc@1; the right compares common hard-panel positive-minus-max-negative cosine margin with full-index best-relevant-minus-best-nonrelevant margin. Associations are descriptive and do not establish mediation or general improvement. Common panel tuples are reused exactly from Phase6.',
'04_online_allocation':'Actual optimized BF16/dropout forward probabilities for Vanilla, Uniform and Fixed SBCL. Within each seed, disjoint50-update bins (last bin26updates) pool probability sums weighted by actual anchor counts. Thin lines are all five seed trajectories; thick lines and bands are the unweighted five-seed mean±sample SD of those per-seed summaries. Hard allocation is pooled H/(H+R), distinct from averaging per-tuple ratios. The dashed50% line marks only the frozen FP32 SBCL calibration target, not a continuously enforced online target. Uniform matches initialization mean total negative mass only. Source probabilities are not parameter-gradient fractions.'}

def main():
    P.registry();out=P.OUT/'figures';out.mkdir(exist_ok=True);records=[]
    style={'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':11,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'}
    def save(fig,name,sources,transform):
        for ax in fig.axes:ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
        fig.savefig(out/(name+'.png'),dpi=320);fig.savefig(out/(name+'.pdf'),metadata={'Title':name,'Subject':CAPTIONS[name],'Creator':'Phase6C source-bound Matplotlib script'});plt.close(fig)
        with Image.open(out/(name+'.png')) as im:size=list(im.size);dpi=im.info.get('dpi');im.verify()
        records.append({'name':name,'caption_and_alt':CAPTIONS[name],'sources':{s:P.I.sha256(P.OUT/s) for s in sources},'transformations':transform,'png_size_px':size,'png_dpi':dpi,'files':{n:P.I.sha256(out/n) for n in [name+'.png',name+'.pdf']},'qa':'Automated export/integrity checked; agent visual inspection recorded separately; human review pending','audience':'Provisional research review figure, no journal/template compliance claimed'})
    with plt.rc_context(style):
        fig,axes=plt.subplots(1,2,figsize=(12.6,5.0),layout='constrained');frames=[pd.read_csv(P.OUT/'tables/val_per_seed_metrics.csv'),pd.read_csv(P.OUT/'tables/test_per_seed_metrics.csv')];methods=['frozen']+P.METHODS
        allvalues=[]
        for ax,f,pop,title in zip(axes,frames,['validation_all1003','duplicate_excluded'],['A  Validation (1003 queries)','B  Test primary (3073 queries)']):
            for x,m in enumerate(methods):
                g=f[(f.condition==m)&(f.population==pop)].sort_values('seed');v=100*g.acc1.to_numpy();allvalues.extend(v);jitter=np.linspace(-.12,.12,len(v)) if len(v)>1 else [0]
                ax.scatter(x+np.array(jitter),v,s=24,marker=MARKERS[m],color=COLORS[m],alpha=.55,zorder=3)
                ax.errorbar(x,v.mean(),yerr=v.std(ddof=1) if len(v)>1 else None,fmt=MARKERS[m],markersize=8,color=COLORS[m],capsize=4,elinewidth=1.4,zorder=4)
            ax.set(xticks=range(6),xticklabels=[SHORT[m] for m in methods],ylabel='Acc@1 (%)',title=title,xlim=(-.5,5.5))
        limits=(np.floor(min(allvalues)*2)/2-.4,np.ceil(max(allvalues)*2)/2+.4)
        for ax in axes:ax.set_ylim(*limits)
        fig.suptitle('Fixed-protocol MPNet retrieval: all five seeds',fontsize=14);save(fig,'01_performance',['tables/val_per_seed_metrics.csv','tables/test_per_seed_metrics.csv'],'Primarypopulationfilter;acc1×100;mean±sampleSD(ddof1),allseedpoints,deterministicjitter;Frozenonepoint.')

        f=pd.read_csv(P.OUT/'tables/cross_encoder_effects.csv');fig,axes=plt.subplots(1,3,figsize=(12.8,3.9),layout='constrained');titles=['C1  Lexical − Random','C2  SBCL − Vanilla','C3  SBCL − Uniform'];lo=min(f.MiniLM_CI_low_pp.min(),f.MPNet_CI_low_pp.min())-.22;hi=max(f.MiniLM_CI_high_pp.max(),f.MPNet_CI_high_pp.max())+.22
        for ax,r,title in zip(axes,f.itertuples(),titles):
            for enc,y,color,mark in [('MiniLM',1,'#6B6B6B','s'),('MPNet',0,'#0072B2','o')]:
                x=getattr(r,enc+'_effect_pp');l=getattr(r,enc+'_CI_low_pp');h=getattr(r,enc+'_CI_high_pp');ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt=mark,color=color,capsize=4,markersize=7)
                ax.annotate(f'{x:+.3f}',(x,y),xytext=(0,14),textcoords='offset points',ha='center',fontsize=10)
            ax.axvline(0,color='#444444',ls='--',lw=1);ax.set(title=title,xlabel='Paired Acc@1 difference (pp)',yticks=[0,1],yticklabels=['MPNet','MiniLM'],ylim=(-.6,1.65),xlim=(lo,hi));ax.grid(axis='x',alpha=.18)
        fig.suptitle('Cross-encoder effects with unadjusted query 95% CIs',fontsize=14);fig.supxlabel('C1 historical MiniLM seed-policy caveat; different original p-value families. See caption and evidence matrix.',fontsize=9)
        save(fig,'02_encoder_effects',['tables/cross_encoder_effects.csv','STATISTICAL_RESULTS.json'],'PreservedsourceeffectandunadjustedqueryCIs;allthreecontrasts;commonppaxis;nointeractioninference.')

        f=frames[1];f=f[(f.population=='duplicate_excluded')&(f.condition!='frozen')];fig,axes=plt.subplots(1,2,figsize=(11.8,5.0),layout='constrained')
        for m in P.METHODS:
            g=f[f.condition==m]
            for ax,x,y,scale in [(axes[0],'lexical_panel_loss','acc1',100),(axes[1],'lexical_panel_margin','retrieval_margin_mean',1)]:
                ax.scatter(g[x],g[y]*scale,marker=MARKERS[m],color=COLORS[m],s=28,alpha=.5);ax.scatter(g[x].mean(),g[y].mean()*scale,marker=MARKERS[m],color=COLORS[m],s=100,label=P.LABELS[m],edgecolor='white',linewidth=.7,zorder=4)
        axes[0].set(title='A  Local loss and retrieval',xlabel='Common unweighted hard-panel loss',ylabel='Full-index Acc@1 (%)');axes[1].set(title='B  Local and global margins',xlabel='Common hard-panel cosine margin',ylabel='Full-index retrieval cosine margin');axes[1].legend(loc='best',frameon=False)
        fig.suptitle('Local diagnostics and global retrieval are distinct evidence',fontsize=14);save(fig,'03_local_global',['tables/test_per_seed_metrics.csv'],'Filterprimary3073;25rawfitpoints;conditionmeans;noassociationtestormediationclaim.')

        f=pd.read_csv(P.OUT/'tables/online_50update_bins.csv');fig,axes=plt.subplots(1,2,figsize=(11.8,4.9),layout='constrained')
        for m,ls in [('vanilla','-'),('uniform','--'),('sbcl','-.')]:
            g=f[f.condition==m]
            for ax,key,scale in [(axes[0],'hard_fraction_pooled',100),(axes[1],'negative_mass',1)]:
                for _,s in g.groupby('seed'):ax.plot(s.update_mean,s[key]*scale,color=COLORS[m],alpha=.15,lw=.65,ls=ls)
                h=g.groupby('bin').agg(x=('update_mean','mean'),mu=(key,'mean'),sd=(key,'std'));x=h.x.to_numpy();mu=h.mu.to_numpy()*scale;sd=h.sd.to_numpy()*scale;ax.plot(x,mu,color=COLORS[m],ls=ls,lw=2.1,label=P.LABELS[m]);ax.fill_between(x,mu-sd,mu+sd,color=COLORS[m],alpha=.12)
        axes[0].axhline(50,color='#444444',ls=':',lw=1.2,label='Frozen calibration reference');axes[0].set(title='A  Actual pooled hard allocation',xlabel='Optimizer update (50-update bins)',ylabel='Hard / total negative probability (%)',ylim=(0,100));axes[1].set(title='B  Actual mean total negative probability',xlabel='Optimizer update (50-update bins)',ylabel='Total negative probability',ylim=(0,None));axes[0].legend(frameon=False,loc='lower right');axes[1].legend(frameon=False,loc='best')
        fig.suptitle('Calibration drift during unchanged two-epoch training',fontsize=14);save(fig,'04_online_allocation',['tables/online_50update_bins.csv','calibration.json'],'Disjoint50updatebins,last26;anchorweightedpooledratioswithinseed;mean±sampleSDacross5seeds;rawseedcurves;noextratuning.')
    P.save(out/'figure_manifest.json',{'created_utc':P.now(),'source_sha256':P.I.sha256(__file__),'figures':records,'rendering':'Matplotlib PNG320dpi/vectorPDF;fixedphysicalpages;noimageediting','human_review':'pending'})
    (out/'CAPTIONS_AND_ALT.md').write_text('# Figure captions and text alternatives\n\n'+''.join('## '+n+'\n\n'+CAPTIONS[n]+'\n\n' for n in CAPTIONS),encoding='utf-8');print('FOUR FIGURES EXPORTED',flush=True)
if __name__=='__main__':main()
