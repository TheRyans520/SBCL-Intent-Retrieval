"""Ten consolidated figures, refining saved earlier tables/templates without refitting."""
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from PIL import Image,ImageDraw
import shared6 as P
C={'original_random':'#3B3B3B','restricted_random':'#356A8A','vanilla':'#956022','uniform':'#66528C','sbcl':'#26634C','lexical':'#8B4965','hard25':'#4B74A7'}
MARK=['o','s','^','D','v'];META=[]
def style(ax):ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#DDDDDD',lw=.6);ax.set_axisbelow(True)
def save(fig,name,title,scope,sources,caption):
    fig.suptitle(title+'\n'+scope,fontsize=12);fig.canvas.draw()
    for ext in ['png','pdf']:fig.savefig(P.OUT/'figures'/f'{name}.{ext}',dpi=320,facecolor='white')
    META.append({'figure':name,'title':title,'scope':scope,'caption_and_alt':caption,'sources':sources,
        'source_sha256':{s:P.I.sha256(P.ROOT/s) for s in sources},'inches':fig.get_size_inches().tolist(),'dpi':320,'publisher':'General coursework research review; venue-specific requirements pending'})
    plt.close(fig)
def points(ax,groups,scale=1):
    for k,(label,color,values) in enumerate(groups):
        v=np.asarray(values)*scale
        for j,x in enumerate(v):ax.scatter(k+(j-(len(v)-1)/2)*.045,x,c=color,marker=MARK[j%5],s=26,zorder=3)
        if len(v)>1:ax.errorbar(k,v.mean(),yerr=v.std(ddof=1),fmt='o',c='black',mfc='white',ms=6,capsize=3,zorder=4)
    ax.set_xticks(range(len(groups)),[g[0] for g in groups],fontsize=8);style(ax)
def main():
    P.ready();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    old=P.read(P.ROOT/'Phase1_Audit/verified_metrics.json');history=P.read(P.ROOT/'Phase1_Audit/independent_results.json')
    methods=['tfidf','frozen','rrf_k60','random','lexical','mixed'];labels=['TF-IDF','Frozen','RRF(k60)','Random','Lexical','Mixed']
    groups=[]
    for m,l,col in zip(methods,labels,['#356A8A','#66737F','#66528C',C['original_random'],C['lexical'],C['vanilla']]):
        names=[f'{m}_s{s}' for s in P.SEEDS] if m in ['random','lexical','mixed'] else [m]
        groups.append((l,col,[old['test'][n]['top1_acc'] for n in names]))
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained');points(axes[0],groups,100);axes[0].set_ylabel('Test Acc@1 (%)');axes[0].set_ylim(70,95)
    d=[100*(old['test'][f'lexical_s{s}']['top1_acc']-old['test'][f'random_s{s}']['top1_acc']) for s in P.SEEDS]
    axes[1].scatter(range(5),d,c=C['lexical']);axes[1].axhline(0,c='#777777',ls=':',lw=1);axes[1].axhline(np.mean(d),c=C['lexical'],ls='--',lw=1);axes[1].set(xticks=range(5),xticklabels=P.SEEDS,xlabel='Paired historical seed',ylabel='Lexical − Random Acc1 (pp)');style(axes[1])
    save(fig,'fig01_original_six_systems','Study I: original controlled result','Historical cohort · all3080 previously evaluated test queries',['Phase1_Audit/verified_metrics.json','Phase1_Audit/independent_results.json'],'Raw5 seeds and sampleSD for trained methods; deterministic TFIDF/Frozen/RRF have one observation, no invented seed SD. Right shows all paired Lexical−Random differences, dashed mean; no cross-cohort pooling.')
    hardness=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m01_hardness_per_seed.csv');div=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m02_intent_sampling.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,4.8),layout='constrained');arms=['random','lexical','mixed'];colors=[C['original_random'],C['lexical'],C['vanilla']]
    points(axes[0],[(a,c,hardness[(hardness.arm==a)&(hardness.metric=='semantic_similarity')]['mean']) for a,c in zip(arms,colors)]);axes[0].set(ylabel='Frozen negative cosine (mean)',ylim=(0,.6))
    points(axes[1],[(a,c,div[div.arm==a].groupby('seed').normalized_entropy.mean()) for a,c in zip(arms,colors)]);axes[1].set(ylabel='Negative-intent entropy / log(76)',ylim=(0,1.02))
    save(fig,'fig02_hardness_diversity','Study II: harder and less diverse negatives','Training-only historical tuple diagnostics · 5 seeds',['Phase3_Analysis/tables/m01_hardness_per_seed.csv','Phase3_Analysis/tables/m02_intent_sampling.csv'],'Refines existing Phase3 hardness/diversity figures into two panels. Means±sampleSD across seeds; tuples/draws are not independent replicates. Hardness and diversity co-vary, not causal isolation.')
    panel=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m03_common_validation_summary.csv');fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for j,(a,c) in enumerate(zip(arms,colors)):
        x=[panel[(panel.system==f'{a}_s{s}')&(panel.panel=='lexical')].loss.iloc[0] for s in P.SEEDS];y=[old['val'][f'{a}_s{s}']['top1_acc']*100 for s in P.SEEDS]
        marker=['o','v','D'][j];ax.scatter(x,y,c=c,s=25,alpha=.8,marker=marker);ax.errorbar(np.mean(x),np.mean(y),xerr=np.std(x,ddof=1),yerr=np.std(y,ddof=1),fmt=marker,c=c,ms=8,capsize=3,label=a)
    ax.set(xlabel='Common unweighted hard-panel loss',ylabel='Validation Acc@1 (%)');style(ax);ax.legend()
    save(fig,'fig03_original_local_global','Study II: local gains and global costs','Historical models · exploratory validation1003',['Phase3_Analysis/tables/m03_common_validation_summary.csv','Phase1_Audit/verified_metrics.json'],'Raw5 fitted seeds and mean±sampleSD in both dimensions. Shared candidate IDs isolate the constructed local diagnostic comparison; no fitted regression or mediation claim.')
    snap=pd.read_csv(P.ROOT/'Phase4_Experiments/tables/snapshot_mass_per_seed.csv');dose=pd.read_csv(P.ROOT/'Phase4_Experiments/tables/per_seed_metrics_diagnostics.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained');ds=['restricted_random','hard25','hard50','hard100_shared'];dc=[C['restricted_random'],C['hard25'],C['vanilla'],C['lexical']]
    for ax,stage in zip(axes[:2],['initial','final']):
        for h,m,c in zip([0,1,2,4],ds,dc):
            g=snap[(snap.condition==m)&(snap.snapshot==stage)];ax.scatter(np.full(5,h*25-1),g.hard_mass_fraction_per_tuple_mean*100,c=c,marker='o',s=20);ax.scatter(np.full(5,h*25+1),g.hard_mass_fraction_pooled*100,c=c,marker='s',s=20)
        ax.plot([0,100],[0,100],c='#777777',ls=':',lw=1);ax.set(xlabel='Hard-negative count (%)',ylabel='Hard fraction of negative mass (%)',title=stage.capitalize(),ylim=(-3,103),xticks=[0,25,50,100]);style(ax)
    for h,m,c in zip([0,1,2,4],ds,dc):
        g=dose[dose.condition==m];axes[2].scatter(np.full(5,h)+np.linspace(-.06,.06,5),g.top1_acc*100,c=c,s=20);axes[2].errorbar(h,g.top1_acc.mean()*100,yerr=g.top1_acc.std()*100,fmt='o',mfc='white',c=c,capsize=3)
    axes[2].set(xlabel='Observed hard count h (of4)',ylabel='Validation Acc@1 (%)',xticks=[0,1,2,4]);style(axes[2])
    fig.legend(handles=[Line2D([],[],c='#444444',marker='o',ls='',label='Mean per-tuple source fraction'),Line2D([],[],c='#444444',marker='s',ls='',label='Ratio of pooled source masses')],loc='outside lower center',ncol=2,fontsize=8)
    save(fig,'fig04_dose_and_mass','Study III: counts, snapshot mass and retrieval','Phase4 · training snapshots / exploratory validation',['Phase4_Experiments/tables/snapshot_mass_per_seed.csv','Phase4_Experiments/tables/per_seed_metrics_diagnostics.csv'],'Refines Phase4 figures. Circles=mean per-tuple fraction, squares=ratio of pooled masses,5 seeds each; snapshots are not online gradients. No h3 point or smoothed dose interpolation; Acc1 bars are seedSD. Phase4 primary C1 Holm p=.06749.')
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    boxes=[(.02,.42,.2,.23,'Shared MiniLM\nmask mean + L2\ncosine / tau=.05'),(.30,.72,.23,.14,'positive: z+ + log1'),(.30,.43,.23,.18,'hard1, hard2\nz_h + log(w_h)'),(.30,.12,.23,.18,'random1, random2\nz_r + log(w_r)'),(.65,.36,.32,.30,'Stable logsumexp\nminus z+\n(no in-batch negatives)')]
    for x,y,w,h,text in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015',fc='#F4F6F7',ec='#555555'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
    for y in [.79,.52,.21]:ax.annotate('',xy=(.29,y),xytext=(.23,.53),arrowprops={'arrowstyle':'->','color':'#555555'});ax.annotate('',xy=(.64,.51),xytext=(.55,y),arrowprops={'arrowstyle':'->','color':'#555555'})
    cal=P.read(P.ROOT/'Phase5_Experiments/calibration.json');wh,wr=cal['weights']['sbcl'];ax.text(.52,.95,f'w_h={wh:.9f}, w_r={wr:.9f}; w_h+w_r=2',ha='center',fontsize=12)
    ax.text(.52,.02,'L = log(exp(z+) + w_h Σ_h exp(z_h) + w_r Σ_r exp(z_r)) − z+',ha='center',fontsize=12)
    save(fig,'fig05_sbcl_method','Study IV: initialization-calibrated source reweighting','Conceptual computation graph with actual frozen loss/weights',['Phase5_Experiments/calibration.json','Experiment_Workspace/phase5/losses.py'],'Conceptual illustration, not measured probability widths or parameter-gradient contributions. Positive weight1; exact full-precision JSON governs computation. Calibration is training-only; no guarantee of continuous50/50 balance.')
    val=pd.read_csv(P.ROOT/'Phase5_Experiments/tables/per_seed_metrics_diagnostics.csv');fig,axes=plt.subplots(1,2,figsize=(9,4.8),layout='constrained');order=['vanilla','uniform','sbcl']
    for ax,metric,factor,label in [(axes[0],'top1_acc',100,'Validation Acc@1 (%)'),(axes[1],'mrr10',1,'Validation MRR@10')]:
        points(ax,[(P.LABELS[m],C[m],val[val.condition==m][metric]) for m in order],factor);ax.set_ylabel(label)
    save(fig,'fig06_controlled_validation','Study IV: controlled validation results','Explored validation1003 · 5 paired seeds',['Phase5_Experiments/tables/per_seed_metrics_diagnostics.csv','Phase5_Experiments/statistical_summary.json'],'Refines Phase5 validation figure with consistent consolidated colors. Identical tuples/non-loss settings; raw5 seeds, mean±sampleSD. C1/C2 Holm p=.00109989/.00019998, query-conditional, not independent confirmation.')
    test=pd.read_csv(P.OUT/'tables/test_metrics_per_seed.csv');main=test[test.population=='duplicate_excluded'];stats=P.read(P.OUT/'FINAL_STATISTICAL_RESULTS.json')['comparisons'];fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    order5=['original_random','restricted_random','vanilla','uniform','sbcl'];points(axes[0],[(P.LABELS[m],C[m],main[main.method==m].acc1) for m in order5],100);axes[0].set_ylabel('Main test Acc@1 (%)')
    for k,cid in enumerate(['C1','C2']):
        row=next(x for x in stats if x['population']=='duplicate_excluded' and x['comparison']==cid and x['endpoint']=='correct');v=list(row['per_seed_differences'].values());axes[1].scatter(k+np.linspace(-.07,.07,5),v,c=C['sbcl'],s=25)
        lo,hi=row['ci95_unadjusted'];mu=row['mean_difference'];axes[1].errorbar(k,mu,yerr=[[mu-lo],[hi-mu]],fmt='D',c='black',mfc='white',capsize=4)
    axes[1].axhline(0,c='#777777',ls=':',lw=1);axes[1].set(xticks=[0,1],xticklabels=['SBCL − Vanilla','SBCL − Uniform'],ylabel='Acc1 difference (pp)');style(axes[1])
    axes[0].set_title('Raw seeds; mean ± sample SD',fontsize=10);axes[1].set_title('Raw paired seeds; mean ± unadjusted query CI95%',fontsize=10)
    save(fig,'fig07_frozen_test','Frozen-method benchmark follow-up','Main duplicate-excluded3073 · previously used official benchmark',['Phase6_Evaluation/tables/test_metrics_per_seed.csv','Phase6_Evaluation/FINAL_STATISTICAL_RESULTS.json'],'Left: raw5 seed accuracies and sampleSD. Right: raw paired seed differences and UNADJUSTED95% query-bootstrap intervals, conditional on5 fitted pairs; Holm p=.00019998 for each main comparison. Random comparisons descriptive, no equivalence claim. All3080 results separately tabulated.')
    online=pd.read_csv(P.ROOT/'Phase5_Experiments/tables/online_50update_bins_per_seed.csv');fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,metric,label in [(axes[0],'hard_fraction_pooled','Pooled hard / negative mass (%)'),(axes[1],'negative_probability_mass','Mean total negative mass (%)')]:
        for j,m in enumerate(['vanilla','uniform','sbcl']):
            g=online[online.condition==m]
            for s,t in g.groupby('seed'):ax.plot(t.update_center,t[metric]*100,c=C[m],alpha=.2,lw=.6)
            a=g.groupby('bin').agg(x=('update_center','mean'),mu=(metric,'mean'),sd=(metric,'std'));x=a.x.to_numpy();mu=a.mu.to_numpy()*100;sd=a.sd.to_numpy()*100
            ax.plot(x,mu,c=C[m],ls=['-','--','-.'][j],label=P.LABELS[m]);ax.fill_between(x,mu-sd,mu+sd,color=C[m],alpha=.1)
        ax.set(xlabel='Update (nonoverlapping50-update bins)',ylabel=label,ylim=(0,100),xlim=(0,1126));style(ax)
    axes[0].axhline(50,c='#777777',ls=':',lw=1);axes[0].text(500,52,'Frozen target; not enforced online',fontsize=8);axes[1].legend(fontsize=8)
    save(fig,'fig08_actual_online','Actual training probability allocation','Phase5 actual forwards · fixed weights; bands=5-seed sampleSD',['Phase5_Experiments/tables/online_50update_bins_per_seed.csv','Phase6_Evaluation/tables/drift_online_scopes.csv'],'Refines existing Phase5 online figures. No extra stochastic forwards during training. Thin seed lines/SD are descriptive, no timepoint inference. Probabilities/logit derivatives are not parameter-gradient source fractions.')
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
    for j,m in enumerate(order5):
        g=main[main.method==m]
        for ax,x,y,scale in [(axes[0],'lexical_panel_loss','acc1',100),(axes[1],'lexical_panel_margin','retrieval_margin_mean',1)]:
            marker=['o','s','D','P','^'][j];ax.scatter(g[x],g[y]*scale,c=C[m],s=22,alpha=.8,marker=marker);ax.scatter(g[x].mean(),g[y].mean()*scale,c=C[m],s=85,edgecolor='black',label=P.LABELS[m],marker=marker)
    axes[0].set(xlabel='Common UNWEIGHTED hard-panel loss',ylabel='Main test Acc@1 (%)');axes[1].set(xlabel='Common hard-panel margin',ylabel='Full-index retrieval margin')
    for ax in axes:style(ax)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,fontsize=8)
    save(fig,'fig09_test_local_global','Test-set local discrimination and global retrieval','Main3073 · same constructed panel tuples for every encoder',['Phase6_Evaluation/tables/test_metrics_per_seed.csv','Phase6_Evaluation/test_panel_manifest.json'],'All5 seeds/large method means; local scores always original unweighted InfoNCE. Constructed hard panel is not a population of naturally difficult queries. SBCL partially recovers global quality with local cost; geometry/probability are not proven mediators.')
    cases=P.read(P.OUT/'representative_cases.json');unique={}
    for c in cases:
        if 'query_id' in c:unique.setdefault(c['query_id'],c)
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    for ax,c in zip(axes.ravel(),list(unique.values())):
        ax.axis('off');qid=c['query_id'];text='Query '+str(qid)+': '+c['text'];lines=textwrap.wrap(text,67)
        lines+=['','Gold: '+c['gold'].replace('_',' '),f'Across5: SBCL-only {c["sbcl_win_seeds"]}, comparator-only {c["comparator_win_seeds"]}, both-wrong {c["both_wrong_seeds"]}']
        for m,r in c['seed13_evidence'].items():lines+=textwrap.wrap('seed13 '+P.LABELS[m]+': '+r['top10'][0]['label'].replace('_',' '),67)
        ax.set_title(P.LABELS[c['comparator']]+' comparison: '+c['category'].replace('_',' '),fontsize=10,loc='left');ax.text(0,.96,'\n'.join(lines),va='top',fontsize=9,linespacing=1.4)
    axes.ravel()[-1].axis('off');axes.ravel()[-1].text(0,.9,'Selection frozen before test outcomes:\nmaximal exclusive-seed count, then smallest ID.\nBoth-wrong category retained.\nOne shared both-wrong query displayed once.\n\nFull top10/text/labels/scores in JSON.\nMachine draft, not human ambiguity labels.',va='top',fontsize=11)
    save(fig,'fig10_query_cases','Representative gains and failures','Main3073 · deterministic selection, no intent-specific tuning',['Phase6_Evaluation/representative_cases.json'],'Five unique queries from six frozen-rule selections; shared both-wrong query deduplicated for display only, all6 records preserved. Selection counts aggregate5 seeds; displayed top1 evidence alwaysseed13. Not false-negative/human annotations or frequency estimates.')
    P.save(P.OUT/'figures/FIGURE_MANIFEST.json',{'figures':META,'source_sha256':P.I.sha256(__file__),'dpi':320,'font':'DejaVu Sans','reuse':'Refined selected existing Phase3/4/5 plots and saved tables; old artifacts untouched; consistent consolidated colors. No duplicate experimental recomputation for visualization.'})
    thumbs=[];qa=[]
    for m in META:
        p=P.OUT/'figures'/(m['figure']+'.png')
        with Image.open(p) as im:
            qa.append({'file':p.name,'pixels':list(im.size),'dpi':list(im.info.get('dpi',[]))});x=im.convert('RGB');x.thumbnail((760,480));canvas=Image.new('RGB',(790,520),'white');canvas.paste(x,((790-x.width)//2,10));ImageDraw.Draw(canvas).text((10,500),p.stem,fill='black');thumbs.append(canvas)
    contact=Image.new('RGB',(1580,2600),'#EEEEEE')
    for k,x in enumerate(thumbs):contact.paste(x,((k%2)*790,(k//2)*520))
    contact.save(P.OUT/'local/figure_contact_sheet.png');P.save(P.OUT/'figures/export_qa.json',{'exports':qa,'agent_visual_review':'pending','human_scientific_venue_review':'pending'})
if __name__=='__main__':main()
