"""Development-only hierarchical clustering, using verified N11 and N12 evidence."""
from __future__ import annotations
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
import json
import platform
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits
from src.data import unsupervised_features as u
from src.models import kmeans_clustering as km

LINKAGES = ("ward", "average")
KS = km.KS
KEY = km.KEY
# Audited N12 output hashes, not a mutable newest-directory pointer.
N12_HASHES = {
    "metrics.csv": "7d79aa7e748b632611a7f1fc24495c6e86a220b725c7c13a8f1d958a3e1b4625",
    "plan.csv": "a74bdd9b39898c5f7dd76603a83316b17afeb227f5492f3cd7218c4a687e7355",
    "stability.csv": "d1a9f90ec7044927f187f453192039230fff0bdc30b9669feb7db87d9eabf565",
    "assignments.csv": "c06113ca81c69e7e10152cc03d3d6acfc92e01663e5d0aeaa77446e5f96a0bb7",
    "centroids.csv": "48f9941e97964de92ac41469b95068c4782fbb28652da26fa8d1bb834ea40172",
}


def verify_kmeans(repo, verified, run_id=None):
    """Locate exactly one audited N12 result; verify every CSV before comparison."""
    root = Path(repo) / "outputs/unsupervised/kmeans"
    if run_id is not None and (Path(run_id).name != run_id or run_id in ("", ".", "..") or "/" in run_id or "\\" in run_id):
        raise ValueError("Invalid N12 run ID")
    candidates = [root / run_id] if run_id else sorted(root.glob("*"))
    matches = []
    for path in candidates:
        f = path / "kmeans_metadata.json"
        if f.is_file():
            meta = json.loads(f.read_text(encoding="utf-8"))
            if meta.get("sha256") == N12_HASHES:
                matches.append((path, meta))
    if len(matches) != 1:
        raise ValueError("Expected exactly one audited N12 run; set its directory name explicitly if duplicated.")
    path, meta = matches[0]
    for name, digest in N12_HASHES.items():
        km.checked_file(path, name, digest)
    if (meta["scope"] != "development_only_kmeans"
        or meta["validation_or_test_used"] is not False
        or meta["input_run"] != verified["run_id"]
        or meta["input_contract_sha256"] != verified["contract_sha"]
        or meta["source_m06_sha256"] != verified["meta"]["source_m06_sha256"]
        or meta["source_m06_run_id"] != verified["meta"]["source_m06_run_id"]
        or meta["development_end"] != u.DEVELOPMENT_END.date().isoformat()
        or meta["k_values"] != list(KS)):
        raise ValueError("N12 scope or input mismatch")
    metrics = pd.read_csv(path / "metrics.csv")
    plan = pd.read_csv(path / "plan.csv")
    expected = {(c,k) for c in verified["matrices"] for k in KS}
    if metrics.duplicated(["configuration","k"]).any() or set(zip(metrics.configuration,metrics.k)) != expected:
        raise ValueError("N12 grid mismatch")
    expected_plan = {name:(aliases[0],digest) for digest,aliases in km.experiment_plan(verified).items() for name in aliases}
    if plan.configuration.duplicated().any() or {r.configuration:(r.representative,r.matrix_sha256) for r in plan.itertuples()} != expected_plan:
        raise ValueError("N12 alias mapping mismatch")
    for row in metrics.itertuples():
        matrix = verified["matrices"][row.configuration]
        rep,digest = expected_plan[row.configuration]
        if (row.representative != rep or row.matrix_sha256 != digest
            or row.rows != len(matrix) or row.features != len(matrix.columns)-len(KEY)):
            raise ValueError("N12 matrix/population mismatch")
    return {"metrics":metrics,"meta":meta,"run_id":path.name,
            "metadata_sha256":km.sha(path/"kmeans_metadata.json")}


def make_tree(x, method):
    x = np.asarray(x,dtype=float)
    if method not in LINKAGES or x.ndim != 2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Invalid linkage or matrix")
    with threadpool_limits(limits=1):
        return linkage(pdist(x,metric="euclidean"),method=method)


def labels_at(tree,k):
    if k not in KS or k >= len(tree)+1:
        raise ValueError("Invalid k")
    labels = cut_tree(tree,n_clusters=[k]).ravel().astype(int)
    if len(np.unique(labels)) != k:
        raise ValueError("Tree cut did not produce exact k")
    return labels


def centres_for(x,labels,k):
    return np.vstack([x[labels==j].mean(axis=0) for j in range(k)])


def nearest_centroid(x,centres):
    return cdist(x,centres,metric="sqeuclidean").argmin(axis=1)


def block_stability(x,codes,tree,method,ks=KS,repeats=km.STABILITY_REPEATS):
    """Matched N12 provider draws; hierarchical out-of-sample proxy is explicit.

    Refit a tree on each 80% provider block. For full-population ARI, assign ALL
    rows to nearest subsample centroid; also report agreement of native tree
    labels on the sampled rows. Frozen N11 scaling; no holdout data.
    """
    providers = np.unique(codes)
    if len(providers)<3:
        raise ValueError("At least three providers required")
    rows = []
    reference = {k:labels_at(tree,k) for k in ks}
    for i in range(repeats):
        seed = km.SEED+i+1
        chosen = np.random.default_rng(seed).choice(providers,size=max(2,int(np.ceil(.8*len(providers)))),replace=False)
        mask = np.isin(codes,chosen)
        sub = make_tree(x[mask],method)
        for k in ks:
            native = labels_at(sub,k)
            centres = centres_for(x[mask],native,k)
            predicted = nearest_centroid(x,centres)
            rows.append({"k":k,"repeat":i+1,"seed":seed,
                "sample_providers":len(chosen),"sample_rows":int(mask.sum()),
                "ari":float(adjusted_rand_score(reference[k],predicted)),
                "native_sample_ari":float(adjusted_rand_score(reference[k][mask],native)),
                "sample_proxy_agreement":float(np.mean(predicted[mask]==native))})
    return rows


def raw_profiles(raw, matrix, labels):
    """Original-unit summary, including valid n and IQR; no imputation."""
    joined = matrix[KEY].assign(cluster=labels).merge(raw,on=KEY,validate="one_to_one")
    if len(joined)!=len(matrix):
        raise ValueError("Raw profile join mismatch")
    rows=[]
    for label,g in joined.groupby("cluster"):
        for feature in u.FEATURES:
            values=g[feature].dropna()
            rows.append({"cluster":int(label),"feature":feature,"rows":len(g),
                "providers":g.org_code.nunique(),"valid_n":len(values),
                "mean":values.mean(),"median":values.median(),
                "q25":values.quantile(.25),"q75":values.quantile(.75)})
    return rows


def run_experiments(verified,ks=KS,repeats=km.STABILITY_REPEATS,methods=LINKAGES):
    metrics, assignments, centroids, stability, profiles, plan = [],[],[],[],[],[]
    trees={}
    for digest,aliases in km.experiment_plan(verified).items():
        rep=aliases[0]
        matrix=km.read_keys(verified["matrices"][rep])
        columns=list(matrix.columns[len(KEY):])
        x=matrix[columns].to_numpy(dtype=float)
        if not np.isfinite(x).all() or max(ks)>len(np.unique(x,axis=0)):
            raise ValueError("Invalid clustering input or k")
        with threadpool_limits(limits=1):
            distances=euclidean_distances(x)
        np.fill_diagonal(distances,0.)
        primary=any(a.startswith(f"{u.PRIMARY}_native_") for a in aliases)
        for alias in aliases:
            plan.append({"configuration":alias,"representative":rep,"matrix_sha256":digest})
        for method in methods:
            tree=make_tree(x,method)
            if primary:
                trees[(rep,method)]=tree
            block=block_stability(x,matrix.org_code.to_numpy(),tree,method,ks,repeats) if primary else []
            stability.extend({"representative":rep,"linkage":method,**r} for r in block)
            for k in ks:
                labels=labels_at(tree,k)
                centres=centres_for(x,labels,k)
                counts=np.bincount(labels,minlength=k)
                providers=pd.DataFrame({"cluster":labels,"org_code":matrix.org_code}).groupby("cluster").org_code.nunique().reindex(range(k),fill_value=0)
                scores=km.score_fit(x,labels,distances)
                inertia=float(np.square(x-centres[labels]).sum())
                ari=[r["ari"] for r in block if r["k"]==k]
                proxy=nearest_centroid(x,centres)
                for alias in aliases:
                    cfg=verified["meta"]["configurations"][alias]
                    metrics.append({"configuration":alias,"representative":rep,"matrix_sha256":digest,
                        "feature_set":cfg["feature_set"],"population":cfg["population"],"method":cfg["method"],
                        "linkage":method,"k":k,"rows":len(x),"features":len(columns),
                        "inertia":inertia,"inertia_per_row":inertia/len(x),**scores,
                        "actual_clusters":len(np.unique(labels)),"min_cluster_rows":int(counts.min()),
                        "min_cluster_pct":float(100*counts.min()/len(x)),
                        "min_cluster_providers":int(providers.min()),
                        "stability_ari_mean":float(np.mean(ari)) if ari else np.nan,
                        "stability_ari_min":float(np.min(ari)) if ari else np.nan,
                        "centroid_proxy_agreement":float(np.mean(proxy==labels)),
                        "passes_size_screen":bool(counts.min()>=np.ceil(.01*len(x)) and providers.min()>=5)})
                a=matrix[KEY].assign(representative=rep,linkage=method,k=k,cluster=labels)
                assignments.append(a)
                for j in range(k):
                    for i,feature in enumerate(columns):
                        centroids.append({"representative":rep,"linkage":method,"k":k,"cluster":j,
                            "feature":feature,"centre":float(centres[j,i]),"cluster_rows":int(counts[j]),
                            "cluster_providers":int(providers[j])})
                profiles.extend({"representative":rep,"linkage":method,"k":k,**r}
                                for r in raw_profiles(verified["profiles"],matrix,labels))
    return {"metrics":pd.DataFrame(metrics),"plan":pd.DataFrame(plan),
        "assignments":pd.concat(assignments,ignore_index=True),"centroids":pd.DataFrame(centroids),
        "stability":pd.DataFrame(stability),"profiles":pd.DataFrame(profiles)},trees


def compare_kmeans(metrics, baseline):
    keys=["configuration","k","matrix_sha256","rows","features"]
    cols=["silhouette","davies_bouldin","calinski_harabasz","inertia_per_row",
          "min_cluster_pct","min_cluster_providers","stability_ari_mean","passes_size_screen"]
    if metrics.duplicated(["configuration","linkage","k"]).any() or baseline.duplicated(["configuration","k"]).any():
        raise ValueError("Duplicate experiment key")
    matched=metrics.merge(baseline[keys+cols],on=keys,how="left",validate="many_to_one",
                          suffixes=("_hierarchical","_kmeans"),indicator=True)
    if not matched["_merge"].eq("both").all():
        raise ValueError("Unmatched K-Means comparison")
    matched=matched.drop(columns="_merge")
    for col in cols[:-1]:
        matched[f"delta_{col}"]=matched[f"{col}_hierarchical"]-matched[f"{col}_kmeans"]
    return matched


def export_results(repo,verified,baseline,tables,trees):
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest=Path(repo)/"outputs/unsupervised/hierarchical"/f"{stamp}_{uuid4().hex[:8]}"
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    for (rep,method),tree in trees.items():
        pd.DataFrame(tree,columns=["left","right","distance","leaves"]).to_csv(dest/f"tree_{rep}_{method}.csv",index=False)
    meta={"schema_version":"1.0","scope":"development_only_hierarchical",
        "input_run":verified["run_id"],"input_contract_sha256":verified["contract_sha"],
        "source_m06_sha256":verified["meta"]["source_m06_sha256"],
        "source_m06_run_id":verified["meta"]["source_m06_run_id"],
        "kmeans_run":baseline["run_id"],"kmeans_metadata_sha256":baseline["metadata_sha256"],
        "kmeans_hashes":N12_HASHES,"development_end":u.DEVELOPMENT_END.date().isoformat(),
        "linkages":list(LINKAGES),"distance":"euclidean","k_values":list(KS),
        "logical_experiments":len(tables["metrics"]),
        "unique_cuts":len(tables["metrics"].drop_duplicates(["matrix_sha256","linkage","k"])),
        "primary_stability_repeats":km.STABILITY_REPEATS,
        "stability_scope":"same provider draws as N12; full-population nearest-centroid proxy and native sample ARI",
        "selection_status":"not_selected","validation_or_test_used":False,
        "python":platform.python_version(),"packages":{p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","threadpoolctl")},
        "module_sha256":km.sha(__file__),
        "sha256":{p.name:km.sha(p) for p in sorted(dest.glob("*.csv"))}}
    (dest/"hierarchical_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    return dest
