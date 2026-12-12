"""Offline leakage metrics for locally generated DLS-OR self-test transcripts.

The observer receives only physical-slot histories, public lengths and epoch
events. Client cache/intent labels serve as ground truth, never as features.
These finite-sample classifiers and linkage scores are not a security proof.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, mutual_info_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler


class Observer:
    """Features use only physical read/write history, lengths, and epoch events."""
    def __init__(self):
        self.epoch=None;self.read_count=defaultdict(int);self.write_count=defaultdict(int)
        self.previous=set();self.seen_batches=defaultdict(int);self.step=0

    def observe(self,trace):
        epoch=trace.get("epoch_id",0)
        if epoch!=self.epoch:
            self.epoch=epoch;self.read_count.clear();self.write_count.clear();self.previous=set();self.seen_batches.clear();self.step=0
        reads=list(map(int,trace['read_slots']));writes=list(map(int,trace['write_slots']))
        current=set(reads);batch=tuple(sorted(reads))
        prior=[self.read_count[s] for s in reads];prior_w=[self.write_count[s] for s in reads]
        denom=max(1,self.step)
        intersection=len(current & self.previous)
        numeric=np.asarray([len(reads),len(writes),trace.get('download_bytes',0)/2**20,
            trace.get('writeback_bytes',0)/2**20,trace.get('request_bytes',0)/1024,
            intersection/max(1,len(current|self.previous)),float(np.mean(prior))/denom if prior else 0,
            max(prior,default=0)/denom,float(np.mean(prior_w))/denom if prior_w else 0,
            self.seen_batches[batch]/denom,len(trace.get('epoch_events',[])),self.step/1000],dtype=np.float32)
        tokens={f"r:{epoch}:{s}":1.0 for s in reads}
        tokens.update({f"w:{epoch}:{s}":1.0 for s in writes})
        tokens.update({f"r_anyepoch:{s}":1.0 for s in reads})
        tokens.update({f"num:{i}":float(v) for i,v in enumerate(numeric)})
        for slot in reads:self.read_count[slot]+=1
        for slot in writes:self.write_count[slot]+=1
        self.seen_batches[batch]+=1;self.previous=current;self.step+=1
        return tokens,numeric


def predict_probabilities(X,labels,train,test,classes):
    prior=(np.bincount(labels[train],minlength=classes)+1).astype(np.float64)
    prior/=prior.sum()
    if len(np.unique(labels[train]))<2:
        return np.tile(prior,(len(test),1)),prior
    classifier=make_pipeline(MaxAbsScaler(),LogisticRegression(C=0.3,max_iter=400,random_state=42))
    classifier.fit(X[train],labels[train])
    raw=classifier.predict_proba(X[test])
    fitted=classifier[-1].classes_.astype(int)
    full=np.tile(prior*0.02,(len(test),1))
    full[:,fitted]+=0.98*raw
    full/=full.sum(axis=1,keepdims=True)
    return full,prior


def pair_auc(traces,keys,seed,*,within_epoch=True):
    rng=np.random.default_rng(seed)
    groups=defaultdict(list)
    for i,key in enumerate(keys):
        group=(traces[i].get('epoch_id',0),key) if within_epoch else key
        groups[group].append(i)
    positives=[]
    for values in groups.values():
        if len(values)>1:
            for j in range(min(len(values)-1,8)):
                positives.append((values[j],values[j+1]))
    if not positives:return None,{"reason":"no matching pairs","positive_pairs":0}
    if len(positives)>2000: positives=[positives[i] for i in rng.choice(len(positives),2000,replace=False)]
    negatives=[]
    by_epoch=defaultdict(list)
    for i,t in enumerate(traces):by_epoch[t.get('epoch_id',0)].append(i)
    for left,_ in positives:
        choices=by_epoch[traces[left].get('epoch_id',0)] if within_epoch else range(len(traces))
        for _ in range(30):
            right=int(rng.choice(choices))
            if keys[right]!=keys[left]:negatives.append((left,right));break
    size=min(len(positives),len(negatives))
    if not size:return None,{"reason":"no negative pairs","positive_pairs":len(positives)}
    readsets=[set(t['read_slots']) for t in traces];writesets=[set(t['write_slots']) for t in traces]
    def jaccard(a,b):return len(a&b)/max(1,len(a|b))
    def score(pair):
        a,b=pair
        return jaccard(readsets[a],readsets[b])+0.5*jaccard(writesets[a],readsets[b])+0.5*jaccard(writesets[a],writesets[b])
    scores=[score(p) for p in positives[:size]]+[score(p) for p in negatives[:size]]
    return float(roc_auc_score([1]*size+[0]*size,scores)),{"positive_pairs":size,"negative_pairs":size,
        "score":"Jaccard(read,read)+0.5*Jaccard(write,read)+0.5*Jaccard(write,write)","within_epoch":within_epoch}


def audit(traces,rows,seed,threads):
    observer=Observer();tokens=[];numeric=[]
    for trace in traces:
        # Explicit whitelist: client labels and cache_hit are never passed to the wire observer.
        wire={key:trace[key] for key in ('epoch_id','read_slots','write_slots','download_bytes','writeback_bytes','request_bytes','epoch_events') if key in trace}
        features,dense=observer.observe(wire);tokens.append(features);numeric.append(dense)
    X=FeatureHasher(n_features=4096,input_type='dict',alternate_sign=False).transform(tokens).tocsr()
    numeric=np.asarray(numeric,dtype=np.float32)
    semantic=np.asarray([r['label'] for r in rows],dtype=np.int32)
    classes=int(semantic.max())+1
    qtype=np.asarray([r['mode'] for r in rows],dtype=np.int32)
    normal=np.asarray([r['role']=='normal' for r in rows])
    split=len(rows)//2
    prefix=np.flatnonzero(normal & (np.arange(len(rows))<split))
    test=np.flatnonzero(normal & (np.arange(len(rows))>=split))
    rng=np.random.default_rng(seed+1001)
    n_known=min(len(prefix),max(20,int(normal.sum()*0.05)))
    train=np.sort(rng.choice(prefix,n_known,replace=False))
    if not len(test):raise ValueError('No temporal holdout queries')
    probabilities,prior=predict_probabilities(X,semantic,train,test,classes)
    accuracy=float(accuracy_score(semantic[test],probabilities.argmax(axis=1)))
    frequencies=np.bincount(semantic[test],minlength=classes).astype(float);frequencies/=frequencies.sum()
    entropy=float(-np.sum(frequencies[frequencies>0]*np.log2(frequencies[frequencies>0])))
    cross_entropy=float(log_loss(semantic[test],probabilities,labels=list(range(classes)))/math.log(2))
    raw_gain=100*(entropy-cross_entropy)/max(entropy,1e-12)
    predicted=probabilities.argmax(axis=1)
    heldout_mi=float(mutual_info_score(semantic[test],predicted)/math.log(2))
    permutation_mi=float(np.mean([mutual_info_score(rng.permutation(semantic[test]),predicted)/math.log(2) for _ in range(20)]))
    null_adjusted_hred=100*max(0.0,heldout_mi-permutation_mi)/max(entropy,1e-12)
    qt_prob,_=predict_probabilities(X,qtype,train,test,4)
    qt_auc=float(roc_auc_score(qtype[test],qt_prob,multi_class='ovr',average='macro')) if len(np.unique(qtype[test]))==4 else None
    semantic_keys=[r['semantic_key'] for r in rows];exact_keys=[r['exact_key'] for r in rows]
    sp,sp_info=pair_auc(traces,semantic_keys,seed)
    sp_exact,exact_info=pair_auc(traces,exact_keys,seed)
    hit=np.asarray([bool(t.get('cache_hit',False)) for t in traces],dtype=np.int32)
    wire_branch=None;direct=None;shape_auc=None;branch_reason=None
    branch_train=prefix;branch_test=test
    if len(np.unique(hit[branch_train]))==2 and len(np.unique(hit[branch_test]))==2:
        branch=ExtraTreesClassifier(n_estimators=80,max_depth=10,min_samples_leaf=6,n_jobs=threads,random_state=seed)
        branch.fit(numeric[branch_train],hit[branch_train])
        wire_branch=float(roc_auc_score(hit[branch_test],branch.predict_proba(numeric[branch_test])[:,1]))
        direct=float(roc_auc_score(hit[branch_test],hit[branch_test]))
        # Counts/lengths alone are constant after M1; measure their constant-score ROC explicitly.
        shape=numeric[branch_test,:5]
        if np.all(np.ptp(shape,axis=0)==0):
            shape_auc=float(roc_auc_score(hit[branch_test],np.full(len(branch_test),0.5)))
    else:branch_reason='one or both temporal partitions contain only one cache branch; AUC not estimable'
    # A stricter identity holdout is additional to the primary temporal test.
    known_keys={semantic_keys[i] for i in train}
    novel=np.asarray([i for i in test if semantic_keys[i] not in known_keys],dtype=np.int64)
    novel_accuracy=None
    if len(novel):
        novel_accuracy=float(accuracy_score(semantic[novel],probabilities[[list(test).index(i) for i in novel]].argmax(axis=1)))
    cross = cross_epoch_auc(traces, semantic_keys, seed)
    return {"H_Red_pct":null_adjusted_hred,"H_Red_raw_predictive_gain_pct":raw_gain,
        "H_Red_heldout_confusion_MI_bits":heldout_mi,"H_Red_permutation_null_MI_bits":permutation_mi,
        "InfAcc":accuracy,"QT_AUC":qt_auc,"SP_AUC":sp,"SP_AUC_exact":sp_exact,
        "Cache_Hist_AUC":wire_branch,"CacheBranch_AUC_direct_label":direct,
        "SP_AUC_within_epoch":sp,"SP_AUC_cross_epoch":cross["auc"],"cross_epoch_pair_details":cross,
        "Cache_Shape_AUC":shape_auc,
        "InfAcc_semantic_identity_holdout":novel_accuracy,
        "cache_hit_rate":float(hit.mean()),"normal_cache_hit_rate":float(hit[normal].mean()),
        "normal_requested_exact_repeat_fraction":float(np.mean([r.get('exact_repeat_requested',False) for r in rows if r['role']=='normal'])),
        "majority_accuracy":float(frequencies.max()),
        "random_prior_accuracy":float(np.sum(frequencies**2)),"test_entropy_bits":entropy,"test_predictive_cross_entropy_bits":cross_entropy,
        "split":{"type":"chronological prefix training, future normal-query holdout; no future labels",
            "known_labelled_query_fraction":0.05,"known_train_queries":len(train),"normal_test_queries":len(test),
            "chosen_probe_train_queries":0,"identity_holdout_queries":len(novel)},
        "SP_pair_details":sp_info,"SP_exact_pair_details":exact_info,"cache_branch_auc_reason":branch_reason,
        "cache_classifier_scope":"ExtraTrees on physical-history summaries, lengths and epoch markers; normal queries only in chronological calibration/holdout; no cache labels in features",
        "H_Red_estimator":"held-out confusion MI of inferred class, minus mean of 20 label-permutation null MI estimates, normalized by held-out marginal entropy and clipped at 0; classifier-specific, not an information-theoretic leakage bound"}


def cross_epoch_auc(traces, keys, seed):
    """Match negative pairs to the positive pair's destination epoch."""
    rng = np.random.default_rng(seed + 2201)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    positives = [(left, right) for values in groups.values()
        for left, right in zip(values[:-1], values[1:])
        if traces[left]["epoch_id"] != traces[right]["epoch_id"]]
    if len(positives) > 2000:
        positives = [positives[i] for i in rng.choice(len(positives), 2000, replace=False)]
    by_epoch = defaultdict(list)
    for i, trace in enumerate(traces):
        by_epoch[trace["epoch_id"]].append(i)
    pairs = []
    for left, right in positives:
        options = [i for i in by_epoch[traces[right]["epoch_id"]] if keys[i] != keys[left]]
        if options:
            pairs.append(((left, right), (left, int(rng.choice(options)))))
    if not pairs:
        return {"auc": None, "reason": "No semantic-intent pairs crossed an epoch boundary"}
    reads = [set(t["read_slots"]) for t in traces]
    writes = [set(t["write_slots"]) for t in traces]
    def jaccard(a, b):
        return len(a & b) / max(1, len(a | b))
    def score(pair):
        a, b = pair
        return jaccard(reads[a], reads[b]) + 0.5 * jaccard(writes[a], reads[b]) + 0.5 * jaccard(writes[a], writes[b])
    positive = [score(a) for a, _ in pairs]
    negative = [score(b) for _, b in pairs]
    return {"auc": float(roc_auc_score([1] * len(pairs) + [0] * len(pairs), positive + negative)),
        "positive_pairs": len(pairs), "negative_pairs": len(pairs),
        "selection": "same anchor and query type, different epochs; negatives match destination epoch",
        "features": "physical read/read, write/read and write/write Jaccard only"}


def sample_standard_deviation(values):
    """Return sample standard deviation; fewer than two values is undefined."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else None
