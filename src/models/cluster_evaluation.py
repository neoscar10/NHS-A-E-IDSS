"""Frozen candidate evaluation: development evidence and target-year 2025 only."""
from __future__ import annotations
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
import json
import platform
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits
from src.data import unsupervised_features as u
from src.data.cohort_selection import load_accepted_m06
from src.models import kmeans_clustering as km
from src.models import hierarchical_clustering as h

N12_RUN = "20261126T022454Z_52e2456e"
N13_RUN = "20261126T025020Z_c353326e"
N12_META_SHA = "bc9de03d223248f1fc72b7328739142d3ea6066b5e06f1ca933bdc1bd136bbef"
N13_META_SHA = "387e42f399be05d58d76c1a27f27bd2df9aca712ef28d306ac5393c837e4bef3"
VALID_START = pd.Timestamp("2024-11-01")
VALID_END = pd.Timestamp("2025-10-01")
KEY = km.KEY
ALGORITHMS = ("kmeans", "ward", "average")
GROUPS = (("P03",2),("P03",3),("P01",2),("P02",2))
CANDIDATES = tuple((f"FS03-R_native_{method}",k,algorithm)
                   for method,k in GROUPS for algorithm in ALGORITHMS)
LEAD = "FS03-R_native_P03__k2__kmeans"
REPEATS = 5
# Proposed development/validation screens; not clinical cut-offs.
MIN_COVERAGE = .95
MIN_OMITTED_ARI = .70
MIN_PROXY = .95
MAX_TAIL = .20


def candidate_id(config,k,algorithm):
    return f"{config}__k{k}__{algorithm}"


def load_evidence(repo, verified):
    """Pin both metadata bytes, all registered output bytes, and the matched grid."""
    repo=Path(repo)
    base=h.verify_kmeans(repo,verified,N12_RUN)
    kroot=repo/"outputs/unsupervised/kmeans"/N12_RUN
    km.checked_file(kroot,"kmeans_metadata.json",N12_META_SHA)
    root=repo/"outputs/unsupervised/hierarchical"/N13_RUN
    meta=json.loads(km.checked_file(root,"hierarchical_metadata.json",N13_META_SHA).read_text(encoding="utf-8"))
    if (meta["scope"]!="development_only_hierarchical" or meta["validation_or_test_used"] is not False
        or meta["input_run"]!=verified["run_id"] or meta["input_contract_sha256"]!=verified["contract_sha"]
        or meta["source_m06_sha256"]!=verified["meta"]["source_m06_sha256"]
        or meta["source_m06_run_id"]!=verified["meta"]["source_m06_run_id"]
        or meta["development_end"]!=u.DEVELOPMENT_END.date().isoformat()
        or meta["kmeans_run"]!=N12_RUN or meta["kmeans_metadata_sha256"]!=N12_META_SHA
        or meta["kmeans_hashes"]!=h.N12_HASHES or meta["linkages"]!=list(h.LINKAGES)
        or meta["distance"]!="euclidean" or meta["k_values"]!=list(km.KS)):
        raise ValueError("N13 evidence scope or provenance mismatch")
    if len(meta["sha256"])!=13:
        raise ValueError("N13 artefact inventory mismatch")
    for rel,digest in meta["sha256"].items():
        km.checked_file(root,rel,digest)
    hm=pd.read_csv(root/"metrics.csv")
    expected={(config,k,link) for config in verified["matrices"] for k in km.KS for link in h.LINKAGES}
    if hm.duplicated(["configuration","k","linkage"]).any() or set(zip(hm.configuration,hm.k,hm.linkage))!=expected:
        raise ValueError("N13 experiment grid mismatch")
    for row in hm.itertuples():
        matrix=verified["matrices"][row.configuration]
        if row.matrix_sha256!=verified["meta"]["sha256"][f"{row.configuration}/matrix.csv"] or row.rows!=len(matrix) or row.features!=len(matrix.columns)-2:
            raise ValueError("N13 matrix mismatch")
    recomputed=h.compare_kmeans(hm,base["metrics"])
    saved=pd.read_csv(root/"comparison.csv")
    keys=["configuration","linkage","k"]
    pd.testing.assert_frame_equal(recomputed.sort_values(keys).reset_index(drop=True),
        saved[recomputed.columns].sort_values(keys).reset_index(drop=True),check_dtype=False,rtol=1e-8,atol=1e-9)
    return {"roots":{"kmeans":kroot,"ward":root,"average":root},
            "metrics":{"kmeans":base["metrics"],"ward":hm[hm.linkage.eq("ward")],"average":hm[hm.linkage.eq("average")]},
            "comparison":recomputed,"n12_meta_sha":N12_META_SHA,"n13_meta_sha":N13_META_SHA}


def frozen_transform(raw,cfg):
    """Use N11 stored centres/scales, without pickle loading or fit calls."""
    dates=u._keys(raw)
    columns=list(cfg["columns"])
    mask=u.complete_mask(raw,cfg["feature_set"],cfg["population"])
    values=raw.loc[mask,columns].astype(float)
    if cfg["method"]=="P02":
        values=u.log_demand(values)
    x=(values.to_numpy()-np.asarray(cfg["centre"]))/np.asarray(cfg["scale"])
    if not np.isfinite(x).all():
        raise ValueError("Invalid transformed values")
    keys=raw.loc[mask,KEY].reset_index(drop=True)
    keys["origin_period"]=dates.loc[mask].to_numpy()
    return keys,x,mask


def validation_profiles(repo,verified):
    panel,manifest=load_accepted_m06(Path(repo))
    if (manifest["dataset"]["sha256"]!=verified["meta"]["source_m06_sha256"]
        or manifest["provenance"]["m06_run_id"]!=verified["meta"]["source_m06_run_id"]):
        raise ValueError("M06 mismatch")
    # Whole source is read for integrity, but all periods beyond the last
    # permissible origin are removed before feature calculation.
    history=panel.loc[pd.to_datetime(panel.period).le(VALID_END)].copy()
    raw=u.build_operational_profiles(history,cutoff=VALID_END)
    result=raw.loc[raw.origin_period.between(VALID_START,VALID_END)].reset_index(drop=True)
    validate_period(result)
    return result


def validate_period(raw):
    dates=u._keys(raw)
    target=dates+pd.DateOffset(months=2)
    if raw.empty or not dates.between(VALID_START,VALID_END).all() or not target.dt.year.eq(2025).all():
        raise ValueError("Only target-year 2025 origins are permitted")
    if "target_period" in raw and not pd.to_datetime(raw.target_period).eq(target).all():
        raise ValueError("Target period mismatch")
    if "history_start" in raw and not pd.to_datetime(raw.history_start).eq(dates-pd.DateOffset(months=11)).all():
        raise ValueError("History window mismatch")


def read_saved_candidates(evidence):
    """Stream large assignment CSVs once per algorithm family."""
    outputs={}
    for family,algorithms in (("kmeans",("kmeans",)),("ward",("ward","average"))):
        root=evidence["roots"][family]
        specs=[]
        for config,k,alg in CANDIDATES:
            if alg not in algorithms:
                continue
            row=evidence["metrics"][alg].query("configuration==@config and k==@k").iloc[0]
            specs.append((config,k,alg,row.representative,row))
        chunks={candidate_id(c,k,a):[] for c,k,a,_,_ in specs}
        for part in pd.read_csv(root/"assignments.csv",dtype={"org_code":str},chunksize=100000):
            for config,k,alg,rep,row in specs:
                mask=part.representative.eq(rep)&part.k.eq(k)
                if alg!="kmeans":
                    mask &= part.linkage.eq(alg)
                if mask.any():
                    chunks[candidate_id(config,k,alg)].append(part.loc[mask,KEY+["cluster"]])
        centres=pd.read_csv(root/"centroids.csv")
        for config,k,alg,rep,row in specs:
            cid=candidate_id(config,k,alg)
            if not chunks[cid]:
                raise ValueError(f"Missing assignments: {cid}")
            assignment=pd.concat(chunks[cid],ignore_index=True)
            assignment=km.read_keys(assignment)
            mask=centres.representative.eq(rep)&centres.k.eq(k)
            if alg!="kmeans":
                mask &= centres.linkage.eq(alg)
            c=centres.loc[mask].pivot(index="cluster",columns="feature",values="centre")
            outputs[cid]=(assignment,c,row)
    return outputs


def cluster_balance(keys,labels,k):
    return [{"cluster":j,"rows":int((labels==j).sum()),
             "providers":int(keys.loc[labels==j,"org_code"].nunique()),
             "share":float((labels==j).mean())} for j in range(k)]


def size_pass(balance,n):
    return all(r["rows"]>=np.ceil(.01*n) and r["providers"]>=5 for r in balance)


def assign(x,centres):
    distances=cdist(x,centres,metric="euclidean")
    order=np.sort(distances,axis=1)
    labels=distances.argmin(axis=1)
    return labels,order[:,0],order[:,1]-order[:,0]


def evaluate_saved(verified,saved,config,k,algorithm):
    cid=candidate_id(config,k,algorithm)
    matrix=verified["matrices"][config]
    cols=list(matrix.columns[2:])
    assignment,c,row=saved[cid]
    joined=matrix[KEY].merge(assignment,on=KEY,validate="one_to_one",how="left")
    if len(assignment)!=len(matrix) or joined.cluster.isna().any():
        raise ValueError("Saved assignment mismatch")
    labels=joined.cluster.to_numpy(dtype=int)
    if set(labels)!=set(range(k)) or list(c.index)!=list(range(k)) or set(c.columns)!=set(cols):
        raise ValueError("Saved cluster IDs or feature schema mismatch")
    centres=c[cols].to_numpy()
    x=matrix[cols].to_numpy()
    if not np.isfinite(centres).all():
        raise ValueError("Non-finite saved centres")
    if algorithm!="kmeans":
        np.testing.assert_allclose(centres,h.centres_for(x,labels,k),rtol=1e-8,atol=1e-9)
    with threadpool_limits(limits=1):
        individual=silhouette_samples(x,labels,metric="euclidean")
    np.testing.assert_allclose(individual.mean(),row.silhouette,rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(np.square(x-centres[labels]).sum(),row.inertia,rtol=1e-7,atol=1e-8)
    proxy,dist,margin=assign(x,centres)
    bal=cluster_balance(matrix,labels,k)
    if min(r["rows"] for r in bal)!=row.min_cluster_rows or min(r["providers"] for r in bal)!=row.min_cluster_providers:
        raise ValueError("Saved balance mismatch")
    # Baseline distance envelope per assigned centroid, not a clinical threshold.
    limits=np.array([np.quantile(dist[proxy==j],.95) if (proxy==j).any() else np.nan for j in range(k)])
    return {"id":cid,"config":config,"k":k,"algorithm":algorithm,"matrix":matrix,
            "x":x,"labels":labels,"proxy":proxy,"centres":centres,"individual":individual,
            "limits":limits,"proxy_agreement":float(np.mean(proxy==labels)),"balance":bal,
            "development_silhouette":float(individual.mean()),"development_size_pass":size_pass(bal,len(matrix)),
            "cfg":verified["meta"]["configurations"][config]}


def full_pipeline_stability(raw,model,repeats=REPEATS):
    """Refit preprocessing and clustering on identical provider subsamples.

    Score omitted-provider assignments against the frozen development centroid
    rule for BOTH families. Native sampled-row ARI is a separate diagnostic.
    """
    matrix=model["matrix"]
    aligned=matrix[KEY].merge(raw,on=KEY,validate="one_to_one")
    if len(aligned)!=len(matrix):
        raise ValueError("Development raw alignment mismatch")
    codes=aligned.org_code.to_numpy()
    providers=np.unique(codes)
    k=model["k"]
    if len(providers)<3:
        raise ValueError("Too few providers")
    result=[]
    for repeat in range(repeats):
        seed=km.SEED+repeat+1
        selected=np.random.default_rng(seed).choice(providers,size=int(np.ceil(.8*len(providers))),replace=False)
        mask=np.isin(codes,selected)
        sample=aligned.loc[mask].reset_index(drop=True)
        cfg=model["cfg"]
        fitted=u.fit_preprocessor(sample,cfg["feature_set"],cfg["method"],population=cfg["population"])
        all_transformed,_=u.transform_profiles(aligned,fitted)
        pd.testing.assert_frame_equal(all_transformed[KEY],matrix[KEY].reset_index(drop=True))
        x=all_transformed[list(cfg["columns"])].to_numpy()
        if mask.all() or len(np.unique(x[mask],axis=0))<k:
            raise ValueError("Invalid provider block")
        if model["algorithm"]=="kmeans":
            m=km.fit_model(x[mask],k,seed)
            native,centres=m.labels_,m.cluster_centers_
        else:
            native=h.labels_at(h.make_tree(x[mask],model["algorithm"]),k)
            centres=h.centres_for(x[mask],native,k)
        pred,_,_=assign(x,centres)
        ref=model["proxy"]
        # ARI=1 for two trivial partitions is not evidence of discrimination.
        informative=len(np.unique(ref[~mask]))>1 and len(np.unique(pred[~mask]))>1
        result.append({"candidate":model["id"],"repeat":repeat+1,"seed":seed,
            "sample_providers":len(selected),"omitted_providers":len(providers)-len(selected),
            "sample_rows":int(mask.sum()),"omitted_rows":int((~mask).sum()),
            "full_proxy_ari":adjusted_rand_score(ref,pred),
            "omitted_proxy_ari":adjusted_rand_score(ref[~mask],pred[~mask]) if informative else np.nan,
            "omitted_informative":informative,
            "native_sample_ari":adjusted_rand_score(model["labels"][mask],native)})
    return result


def temporal_evaluate(raw,model):
    validate_period(raw)
    keys,x,mask=frozen_transform(raw,model["cfg"])
    if len(keys)==0:
        raise ValueError("No complete validation rows")
    labels,dist,margin=assign(x,model["centres"])
    bal=cluster_balance(keys,labels,model["k"])
    beyond=dist>model["limits"][labels]
    # Undefined training envelope fails the review gate instead of silently passing.
    known=np.isfinite(model["limits"][labels])
    beyond=beyond|~known
    score=np.nan
    if 1<len(np.unique(labels))<len(labels):
        with threadpool_limits(limits=1):
            score=float(silhouette_samples(x,labels).mean())
    a=keys.assign(candidate=model["id"],cluster=labels,distance=dist,margin=margin,
                  outside_development_p95=beyond,target_period=keys.origin_period+pd.DateOffset(months=2))
    ledger=raw[KEY].copy().assign(candidate=model["id"],included=mask.to_numpy())
    ledger["target_period"]=ledger.origin_period+pd.DateOffset(months=2)
    monthly=a.groupby("target_period").agg(assigned=("cluster","size"),providers=("org_code","nunique"),
             tail_share=("outside_development_p95","mean")).reset_index()
    eligible=ledger.groupby("target_period").size().rename("eligible").reset_index()
    monthly=eligible.merge(monthly,on="target_period",how="left")
    monthly["assigned"]=monthly.assigned.fillna(0).astype(int)
    monthly["providers"]=monthly.providers.fillna(0).astype(int)
    monthly["coverage"]=monthly.assigned/monthly.eligible
    monthly["candidate"]=model["id"]
    shares=a.groupby(["target_period","cluster"]).size().rename("rows").reset_index()
    shares["candidate"]=model["id"]
    summary={"candidate":model["id"],"eligible":len(raw),"assigned":len(keys),
        "coverage":len(keys)/len(raw),"providers":keys.org_code.nunique(),
        "validation_silhouette":score,"tail_share":float(beyond.mean()),
        "validation_size_pass":size_pass(bal,len(keys)),
        "occupied_clusters":len(np.unique(labels))}
    return summary,a,ledger,bal,monthly,shares


def evaluate(verified,evidence,validation):
    saved=read_saved_candidates(evidence)
    models={}
    summaries,individuals,balances,blocks,assignments,ledgers,months,shares,profiles=[],[],[],[],[],[],[],[],[]
    for config,k,algorithm in CANDIDATES:
        m=evaluate_saved(verified,saved,config,k,algorithm)
        models[m["id"]]=m
        cid=m["id"]
        individuals.append(m["matrix"][KEY].assign(candidate=cid,cluster=m["labels"],silhouette=m["individual"]))
        balances.extend({"candidate":cid,"split":"development",**r} for r in m["balance"])
        profiles.extend({"candidate":cid,"split":"development",**r} for r in h.raw_profiles(verified["profiles"],m["matrix"],m["labels"]))
        stability=full_pipeline_stability(verified["profiles"],m)
        blocks.extend(stability)
        vs,a,ledger,bal,monthly,share=temporal_evaluate(validation,m)
        assignments.append(a);ledgers.append(ledger);months.append(monthly);shares.append(share)
        balances.extend({"candidate":cid,"split":"validation",**r} for r in bal)
        profiles.extend({"candidate":cid,"split":"validation",**r} for r in h.raw_profiles(validation,a,a.cluster.to_numpy()))
        ari=pd.Series([r["omitted_proxy_ari"] for r in stability],dtype=float)
        summaries.append({**vs,"configuration":config,"k":k,"algorithm":algorithm,
            "development_silhouette":m["development_silhouette"],"development_size_pass":m["development_size_pass"],
            "development_proxy_agreement":m["proxy_agreement"],"omitted_ari_median":ari.median(),
            "informative_repeats":int(ari.notna().sum()),
            "negative_silhouette_share":float((m["individual"]<0).mean())})
    summary=pd.DataFrame(summaries)
    summary["passes_review_gate"]=(summary.development_size_pass & summary.validation_size_pass
        & summary.coverage.ge(MIN_COVERAGE) & summary.omitted_ari_median.ge(MIN_OMITTED_ARI)
        & summary.informative_repeats.eq(REPEATS) & summary.development_proxy_agreement.ge(MIN_PROXY)
        & summary.tail_share.le(MAX_TAIL))
    # Retain lead only if all proposed gates pass; other candidates require
    # documented human review. No cross-geometry silhouette maximisation.
    summary["recommendation"]=np.where(summary.passes_review_gate,"eligible_for_review","does_not_pass_review_gate")
    summary.loc[summary.candidate.eq(LEAD)&summary.passes_review_gate,"recommendation"]="provisional_lead"
    tables={"candidate_summary":summary,"individual_silhouettes":pd.concat(individuals,ignore_index=True),
        "balance":pd.DataFrame(balances),"stability":pd.DataFrame(blocks),
        "validation_assignments":pd.concat(assignments,ignore_index=True),
        "validation_eligibility":pd.concat(ledgers,ignore_index=True),"monthly_coverage":pd.concat(months,ignore_index=True),
        "monthly_clusters":pd.concat(shares,ignore_index=True),"profiles":pd.DataFrame(profiles)}
    return tables,models


def export_results(repo,verified,evidence,tables,models):
    dest=Path(repo)/"outputs/unsupervised/evaluation"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    frozen={cid:{"configuration":m["config"],"algorithm":m["algorithm"],"k":m["k"],
        "preprocessing":m["cfg"],"centres":m["centres"].tolist(),
        "distance_p95":[float(v) if np.isfinite(v) else None for v in m["limits"]]} for cid,m in models.items()}
    (dest/"frozen_candidates.json").write_text(json.dumps(frozen,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    meta={"schema_version":"1.0","scope":"development_and_2025_validation_only","input_run":verified["run_id"],
        "input_contract_sha256":verified["contract_sha"],"source_m06_sha256":verified["meta"]["source_m06_sha256"],
        "source_m06_run_id":verified["meta"]["source_m06_run_id"],
        "n12_run":N12_RUN,"n13_run":N13_RUN,"n12_metadata_sha256":evidence["n12_meta_sha"],"n13_metadata_sha256":evidence["n13_meta_sha"],
        "development_end":u.DEVELOPMENT_END.date().isoformat(),"validation_origin_start":VALID_START.date().isoformat(),
        "validation_origin_end":VALID_END.date().isoformat(),"target_year":2025,"test_used":False,
        "assignment_rule":"frozen nearest centroid for both families","seed":km.SEED,"stability_repeats":REPEATS,
        "review_gates":{"min_coverage":MIN_COVERAGE,"min_omitted_ari":MIN_OMITTED_ARI,"min_proxy":MIN_PROXY,"max_tail":MAX_TAIL,"min_cluster_share":.01,"min_providers":5},
        "selection_status":"human_review_pending","provisional_lead":LEAD if tables["candidate_summary"].query("recommendation=='provisional_lead'").shape[0] else None,
        "python":platform.python_version(),"packages":{p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","threadpoolctl")},
        "module_sha256":km.sha(__file__),"sha256":{p.name:km.sha(p) for p in sorted(dest.iterdir())}}
    (dest/"evaluation_metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest
