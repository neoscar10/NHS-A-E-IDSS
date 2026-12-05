"""Development-only K-Means experiments on the verified notebook 11 output."""
from __future__ import annotations
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits
from src.data import unsupervised_features as u

AUDITED_RUN = "20261126T021257Z_3c0bb5d2"
AUDITED_CONTRACT_SHA = "da7cbda82cd82e6bce7cd13670deb5eaf4c7af391a19a8d6a8c3df10800b0533"
KS = tuple(range(2, 9))
SEED = 42
N_INIT = 50
STABILITY_REPEATS = 5
KEY = list(u.KEY)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_file(root, rel, expected):
    root = Path(root).resolve()
    relative = Path(rel)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe artefact path: {rel}")
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or checksum mismatch: {rel}")
    return path


def read_keys(frame):
    frame = frame.copy()
    frame["origin_period"] = u._keys(frame)
    if frame.origin_period.gt(u.DEVELOPMENT_END).any():
        raise ValueError("Non-development origin found")
    return frame


def key_hashes(frame):
    keys = frame[KEY].sort_values(KEY)
    return {hashlib.sha256(keys.to_csv(index=False, lineterminator=eol).encode()).hexdigest()
            for eol in ("\n", "\r\n")}


def config_grid():
    return {f"{fs}_{pop}_{method}": (fs, pop, method)
            for fs in u.FEATURE_SETS for pop in ("native", "common")
            for method in u.PREPROCESSORS}


def verify_run(repo, run_id=AUDITED_RUN, expected_contract_sha=AUDITED_CONTRACT_SHA):
    """Verify all registered bytes before fitting; never deserialize joblib inputs."""
    repo = Path(repo).resolve()
    if Path(run_id).name != run_id or run_id in ("", ".", "..") or "/" in run_id or "\\" in run_id:
        raise ValueError("Supply an explicit run directory name")
    root = repo / "outputs/unsupervised/features" / run_id
    contract = checked_file(root, "feature_contract.json", expected_contract_sha)
    meta = json.loads(contract.read_text(encoding="utf-8"))
    if (meta["schema_version"] != "1.0" or meta["scope"] != "development_only_preprocessing"
        or meta["development_end"] != u.DEVELOPMENT_END.date().isoformat()
        or meta["cluster_fitted"] is not False or meta["validation_or_test_transformed"] is not False
        or meta["primary_feature_set"] != u.PRIMARY
        or meta["feature_sets"] != {k:list(v) for k,v in u.FEATURE_SETS.items()}):
        raise ValueError("Unexpected N11 contract or temporal scope")
    configs = config_grid()
    expected_paths = {"configuration_summary.csv", "development_profiles.csv"}
    expected_paths |= {f"{key}/{name}" for key in configs
                       for name in ("matrix.csv", "eligibility.csv", "preprocessor.joblib")}
    if set(meta["configurations"]) != set(configs) or set(meta["sha256"]) != expected_paths:
        raise ValueError("Incomplete configuration inventory")
    for rel, digest in meta["sha256"].items():
        checked_file(root, rel, digest)
    local = json.loads((repo / "docs/model_input_manifest.json").read_text(encoding="utf-8"))
    if (local["dataset"]["sha256"] != meta["source_m06_sha256"]
        or local["provenance"]["m06_run_id"] != meta["source_m06_run_id"]):
        raise ValueError("M06 manifest mismatch")
    checked_file(repo, local["dataset"]["repository_relative_path"], meta["source_m06_sha256"])
    for name in ("unsupervised_features.py", "unsupervised_exploration.py"):
        raw = (repo / "src/data" / name).read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        if meta["source_module_sha256"][name] not in {
            hashlib.sha256(v).hexdigest() for v in (lf, lf.replace(b"\n", b"\r\n"))
        }:
            raise ValueError(f"N11 source mismatch: {name}")
    profiles = read_keys(pd.read_csv(root/"development_profiles.csv",dtype={"org_code":str}))
    summary = pd.read_csv(root/"configuration_summary.csv",keep_default_na=False)
    if len(summary) != len(configs) or set(summary.configuration) != set(configs):
        raise ValueError("Invalid configuration summary")
    summary = summary.set_index("configuration")
    if meta["source_m06_sha256"] == u.EXPECTED_SHA and (
        len(profiles) != u.EXPECTED_DEVELOPMENT or profiles.org_code.nunique() != 124
        or int(u.complete_mask(profiles, u.COMMON).sum()) != u.EXPECTED_PRESSURE
    ):
        raise ValueError("Audited population mismatch")
    matrices = {}
    for key,(fs,pop,method) in configs.items():
        cfg = meta["configurations"][key]
        cols = list(u.FEATURE_SETS[fs])
        if (cfg["feature_set"],cfg["population"],cfg["method"],cfg["columns"]) != (fs,pop,method,cols):
            raise ValueError(f"Configuration mismatch: {key}")
        mask = u.complete_mask(profiles,fs,pop)
        expected = profiles.loc[mask,KEY].reset_index(drop=True)
        matrix = read_keys(pd.read_csv(root/key/"matrix.csv",dtype={"org_code":str}))
        ledger = read_keys(pd.read_csv(root/key/"eligibility.csv",dtype={"org_code":str}))
        if list(matrix.columns) != KEY+cols:
            raise ValueError(f"Predictor order mismatch: {key}")
        pd.testing.assert_frame_equal(matrix[KEY],expected)
        pd.testing.assert_frame_equal(ledger[KEY],profiles[KEY].reset_index(drop=True))
        if not pd.api.types.is_bool_dtype(ledger.included) or not np.array_equal(ledger.included,mask):
            raise ValueError(f"Eligibility mismatch: {key}")
        if (len(matrix)!=cfg["fit_rows"] or matrix.org_code.nunique()!=cfg["fit_providers"]
            or cfg["fit_keys_sha256"] not in key_hashes(expected)
            or cfg["fit_start"]!=expected.origin_period.min().date().isoformat()
            or cfg["fit_end"]!=expected.origin_period.max().date().isoformat()):
            raise ValueError(f"Fit provenance mismatch: {key}")
        s = summary.loc[key]
        if (s.feature_set,s.population,s.method,int(s.features),int(s.fit_rows),
            int(s.excluded_rows),int(s.fit_providers),s.fit_end,s.constant_features) != (
            fs,pop,method,len(cols),len(matrix),len(profiles)-len(matrix),cfg["fit_providers"],
            cfg["fit_end"],", ".join(cfg["constant_features"])):
            raise ValueError(f"Summary mismatch: {key}")
        values = profiles.loc[mask,cols].astype(float)
        if method=="P02":
            values = u.log_demand(values)
        centre,scale = np.asarray(cfg["centre"]),np.asarray(cfg["scale"])
        if centre.shape!=(len(cols),) or scale.shape!=centre.shape or not np.isfinite(centre).all() or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError(f"Invalid scaling parameters: {key}")
        # Recompute only on development for audit; use original exported matrices for fits.
        scaler = u.make_preprocessor("P03" if method=="P03" else "P01").fit(values).named_steps["scale"]
        np.testing.assert_allclose(centre,scaler.center_ if method=="P03" else scaler.mean_,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(scale,scaler.scale_,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(matrix[cols].to_numpy(),(values.to_numpy()-centre)/scale,rtol=1e-8,atol=1e-9)
        matrices[key]=matrix
    return {"root":root,"meta":meta,"profiles":profiles,"matrices":matrices,
            "contract_sha":expected_contract_sha,"run_id":run_id}


def experiment_plan(verified):
    groups={}
    for key in verified["matrices"]:
        digest=verified["meta"]["sha256"][f"{key}/matrix.csv"]
        groups.setdefault(digest,[]).append(key)
    rank=lambda key:(not key.startswith(f"{u.PRIMARY}_native_"),"_common_" in key,key)
    return {d:sorted(names,key=rank) for d,names in sorted(groups.items())}


def fit_model(x,k,seed=SEED):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k,init="k-means++",n_init=N_INIT,random_state=seed,
                      algorithm="lloyd",max_iter=300,tol=1e-4).fit(x)


def score_fit(x,labels,distances):
    if not 2<=len(np.unique(labels))<len(x):
        return {"silhouette":np.nan,"davies_bouldin":np.nan,"calinski_harabasz":np.nan}
    with threadpool_limits(limits=1):
        return {"silhouette":float(silhouette_score(distances,labels,metric="precomputed")),
                "davies_bouldin":float(davies_bouldin_score(x,labels)),
                "calinski_harabasz":float(calinski_harabasz_score(x,labels))}


def provider_stability(x,codes,reference,k,repeats=STABILITY_REPEATS):
    """Conditional stability: 80% provider blocks, frozen scaling, full-set ARI."""
    providers=np.unique(codes)
    if len(providers)<3:
        raise ValueError("At least three providers required")
    rows=[]
    for i in range(repeats):
        seed=SEED+i+1
        selected=np.random.default_rng(seed).choice(providers,size=max(2,int(np.ceil(.8*len(providers)))),replace=False)
        mask=np.isin(codes,selected)
        if len(np.unique(x[mask],axis=0))<k:
            raise ValueError("Insufficient distinct profiles in provider subsample")
        model=fit_model(x[mask],k,seed)
        with threadpool_limits(limits=1):
            predicted=model.predict(x)
        rows.append({"repeat":i+1,"seed":seed,"sample_providers":len(selected),
                     "sample_rows":int(mask.sum()),"ari":float(adjusted_rand_score(reference,predicted))})
    return rows


def run_experiments(verified,ks=KS,stability_repeats=STABILITY_REPEATS):
    """All registered configurations, exact aliases cached; no final selection."""
    metrics,assignments,centroids,stability,plan=[],[],[],[],[]
    for digest,aliases in experiment_plan(verified).items():
        key=aliases[0]
        matrix=verified["matrices"][key]
        columns=list(matrix.columns[len(KEY):])
        x=matrix[columns].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite clustering input")
        distinct=len(np.unique(x,axis=0))
        with threadpool_limits(limits=1):
            distances=euclidean_distances(x)
        np.fill_diagonal(distances,0.)
        for alias in aliases:
            plan.append({"configuration":alias,"representative":key,"matrix_sha256":digest,"is_alias":alias!=key})
        primary=any(a.startswith(f"{u.PRIMARY}_native_") for a in aliases)
        for k in ks:
            if k not in KS or k>=len(x) or k>distinct:
                raise ValueError(f"Invalid k={k} for {key}")
            model=fit_model(x,k)
            labels=model.labels_
            counts=np.bincount(labels,minlength=k)
            providers=pd.DataFrame({"label":labels,"org_code":matrix.org_code}).groupby("label").org_code.nunique().reindex(range(k),fill_value=0)
            scores=score_fit(x,labels,distances)
            block=provider_stability(x,matrix.org_code.to_numpy(),labels,k,stability_repeats) if primary else []
            stability.extend({"representative":key,"k":k,**r} for r in block)
            ari=[r["ari"] for r in block]
            for alias in aliases:
                cfg=verified["meta"]["configurations"][alias]
                metrics.append({"configuration":alias,"representative":key,"matrix_sha256":digest,
                    "feature_set":cfg["feature_set"],"population":cfg["population"],"method":cfg["method"],
                    "k":k,"rows":len(x),"features":len(columns),"inertia":float(model.inertia_),
                    "inertia_per_row":float(model.inertia_/len(x)),**scores,
                    "actual_clusters":int(np.count_nonzero(counts)),"min_cluster_rows":int(counts.min()),
                    "min_cluster_pct":float(100*counts.min()/len(x)),
                    "min_cluster_providers":int(providers.min()),"iterations":int(model.n_iter_),
                    "stability_ari_mean":float(np.mean(ari)) if ari else np.nan,
                    "stability_ari_min":float(np.min(ari)) if ari else np.nan,
                    "passes_size_screen":bool(counts.min()>=np.ceil(.01*len(x)) and providers.min()>=5)})
            a=matrix[KEY].copy()
            a["representative"],a["k"],a["cluster"]=key,k,labels
            assignments.append(a)
            for cluster in range(k):
                for j,feature in enumerate(columns):
                    centroids.append({"representative":key,"k":k,"cluster":cluster,
                        "feature":feature,"centre":float(model.cluster_centers_[cluster,j]),
                        "cluster_rows":int(counts[cluster]),"cluster_providers":int(providers[cluster])})
    return {"metrics":pd.DataFrame(metrics),"plan":pd.DataFrame(plan),
            "assignments":pd.concat(assignments,ignore_index=True),
            "centroids":pd.DataFrame(centroids),"stability":pd.DataFrame(stability)}


def export_results(repo,verified,tables):
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest=Path(repo)/"outputs/unsupervised/kmeans"/f"{stamp}_{uuid4().hex[:8]}"
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/f"{name}.csv",index=False)
    metadata={"schema_version":"1.0","scope":"development_only_kmeans",
        "input_run":verified["run_id"],"input_contract_sha256":verified["contract_sha"],
        "source_m06_sha256":verified["meta"]["source_m06_sha256"],
        "source_m06_run_id":verified["meta"]["source_m06_run_id"],
        "development_end":u.DEVELOPMENT_END.date().isoformat(),"seed":SEED,"n_init":N_INIT,
        "k_values":sorted(tables["metrics"].k.unique().tolist()),"stability_repeats":STABILITY_REPEATS,
        "stability_scope":"primary only, 80% provider subsamples, frozen scaling",
        "logical_experiments":len(tables["metrics"]),
        "unique_experiments":len(tables["metrics"].drop_duplicates(["matrix_sha256","k"])),
        "verified_input_files":len(verified["meta"]["sha256"]),
        "selection_status":"not_selected","validation_or_test_used":False,
        "python":platform.python_version(),
        "packages":{p:version(p) for p in ("numpy","pandas","scikit-learn","threadpoolctl")},
        "module_sha256":sha(__file__),
        "sha256":{p.name:sha(p) for p in sorted(dest.glob("*.csv"))}}
    (dest/"kmeans_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return dest
