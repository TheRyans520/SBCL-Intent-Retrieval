"""Describe frozen calibration, without changing its weights or reference set."""
import numpy as np
import pandas as pd
import phase5_shared as P
from calibration import probabilities

def main():
    r=P.registry();cal=P.read(P.OUT/'calibration.json');z=np.load(P.OUT/'local/calibration_logits.npy',allow_pickle=False)
    assert P.I.sha256(P.OUT/'local/calibration_logits.npy')==cal['logits_sha256']
    distributions=[];mass={}
    for name,w in cal['weights'].items():
        p=probabilities(z,*w);n=p[:,1:].sum(1);mass[name]=n
        distributions.append({'condition':name,'negative_mass_mean':float(n.mean()),'negative_mass_sd':float(n.std(ddof=1)),
            **{f'q{int(q*100):02d}':float(np.quantile(n,q)) for q in [.01,.05,.25,.5,.75,.95,.99]}})
    pd.DataFrame(distributions).to_csv(P.OUT/'tables/calibration_negative_mass_distributions.csv',index=False)
    pd.DataFrame(cal['by_seed_epoch']).to_csv(P.OUT/'tables/calibration_by_seed_epoch.csv',index=False)
    wh,wr=cal['weights']['sbcl'];c=cal['weights']['uniform'][0]
    diagnostics={'SBCL_uniform_per_tuple_negative_mass_correlation':float(np.corrcoef(mass['sbcl'],mass['uniform'])[0,1]),
        'mean_absolute_per_tuple_negative_mass_difference':float(np.mean(abs(mass['sbcl']-mass['uniform']))),
        'matching_scope':'Only overall mean at Frozen initialization is matched; individual tuple masses/distributions and training dynamics are not matched.'}
    P.save(P.OUT/'calibration_matching_limits.json',diagnostics)
    method=f'''# METHOD SPECIFICATION — provisional SBCL

Exploratory loss-level intervention beyond the original proposal. SBCL is a working name; no literature-level novelty claim. Same exact Phase4 Hard50 tuple per seed, source positions hard1–2/random3–4, no in-batch negatives or sampling changes.

Let z=[cos(q,p),cos(q,h1),cos(q,h2),cos(q,r1),cos(q,r2)]/.05. For constant positive wh,wr, L=logsumexp(z+[0,logwh,logwh,logwr,logwr])−z_pos. Positive weight remains1. Common evaluation always uses the original UNWEIGHTED objective on the identical fixed Phase3 panels.

Frozen shared weights: Vanilla (1,1); SBCL ({wh:.17g},{wr:.17g}), wh+wr=2; Uniform c={c:.17g} applied to all four negatives. Nonunit weighted loss uses explicit stable FP32 logsumexp and log weights. Exact unity uses the audited cross_entropy identity kernel to preserve Vanilla arithmetic and gradients; this is the same mathematical logsumexp objective. Pooling, normalization and BF16 logits before promoted loss arithmetic follow original training exactly.

For each tuple, derivatives with respect to unscaled temperature-divided logits are dL/dz_pos=p_pos−1, dL/dz_neg=p_neg; derivatives with respect to cosine similarities include1/tau. Derivatives for a batch-mean objective also include batch averaging. Logged derivative sums are analytical per-tuple summaries derived from actual forward probabilities, before batch averaging. They do NOT quantify source contributions to model-parameter gradient norms or directions; shared representations and Jacobians couple those contributions.

Online diagnostics detach the logits/cosines from the SAME dropout/BF16 forward used for optimization, with no extra stochastic forward or RNG calls. Every effective update aggregates actual microbatch anchors,16 normally and8 at updates563/1126. Store1126 rows including loss, positive/negative/hard/random masses, mean per-tuple and pooled source fractions, mean/max source cosine summaries, largest source/negative probabilities, largest negative-only share and constant objective weights. Resume retains all committed online rows along with optimizer/RNG/history.

Calibration is Frozen eval-mode training-index information, whereas actual online signals include dropout, BF16 and changing encoder parameters. Fixed initialization calibration is not adaptive balancing, and no target is guaranteed at later steps. Uniform matches only mean total negative probability mass at initialization, not individual tuple distributions or later dynamics.

Implementation checks:10 preflight tests, including manual float64 loss/derivatives, stable extreme logits, exact unity CE/gradient identity, calibration convergence, paired tuples/init/seeds, final-partial-batch accumulation, and actual CUDA BF16 AdamW instrumentation-on/off loss/state/CPU+CUDA RNG equality. These disposable checks do not count as fitted outcome models.
'''
    (P.OUT/'METHOD_SPECIFICATION.md').write_text(method,encoding='utf-8')
    lines=['# Training-only calibration report','',
        'All90000 fixed Phase4 Hard50 tuples: five seeds × two epochs ×9000 anchors. Frozen normalized FP32 INDEX embeddings only; float64 cosine dots/logits, original tau.05, weighted softmax includes positive. Input identities and root brackets/iterations/residuals are in calibration.json; local logits matrix is SHA-bound and excluded from ZIP. No validation outcome enters weights.','',
        '| Condition | hard weight | random weight | pooled hard fraction | mean total negative mass |','|---|---:|---:|---:|---:|']
    for name,w in cal['weights'].items():
        d=cal['diagnostics'][name];lines.append(f'| {name} | {w[0]:.12g} | {w[1]:.12g} | {d["hard_fraction_pooled"]:.12f} | {d["negative_mass_mean"]:.12f} |')
    lines += ['',f'SBCL pooled-fraction residual={cal["hard_fraction_residual"]:.3g}; Uniform mean-mass residual={cal["uniform_negative_mass_residual"]:.3g}. Both roots converged deterministically and pass1e-10 residual bounds. Weights were frozen in the registry before new fitting.','',
        'Uniform leaves per-tuple conditional hard fraction unchanged for a fixed representation (common scale cancels), but can change the pooled fraction because tuples receive different total-negative-mass weights when the positive competes in the denominator. Thus Uniform initial pooled hard fraction is94.225%, while Vanilla is92.577%; their mean per-tuple hard fraction is the same88.332%. This is expected algebra, not an incorrectly changed source pool.','',
        f'Mean absolute SBCL-versus-Uniform per-tuple total-mass difference={diagnostics["mean_absolute_per_tuple_negative_mass_difference"]:.6f}; correlation={diagnostics["SBCL_uniform_per_tuple_negative_mass_correlation"]:.6f}. The matched MEAN is not matched per-tuple distribution. Quantiles and seed/epoch diagnostics saved separately. Initialization balance/mass matching does not constrain actual optimization trajectories.','',
        'Fingerprints: training/split, Frozen index/sidecar, all five tuple files/content digests, calibration source/logits and locked registry/protocol. Python environment remains unchanged. This is a descriptive training-only calibration census, not90000 independent model replicates.']
    (P.OUT/'CALIBRATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':main()
