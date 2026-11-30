"""CNN / GNN simulation evaluation on ALL 5 outer circuit folds (same protocol as the classical ladder in tabular.py).
Reuses the definitions of nn.py unchanged (inputs, models, train, fixed hyper-parameters, early stopping on 20 % of the
training circuits). Only the simulation evaluation is repeated; ZeMA scoring and leave-one-topology-out are NOT rerun
(the ZeMA models were already trained on all sim circuits, see nn_results.json).
Output: nn_results_5fold.json  (pooled R2 over all held-out cycles + per-fold mean / std)
Run: python nn_5fold.py"""
import sys, json, time
src = open("nn.py", encoding="utf-8").read().split("# ------------------------------------------------------------------ 1D-CNN")[0]
exec(compile(src, "nn.py", "exec"))
t0 = time.time()
out = {}


def evaluate(name, make, bf, targets):
    pred = np.full((SIM["N"], len(targets)), np.nan); per_fold = {COMPS[c]: [] for c in targets}
    for f in range(5):
        te = np.flatnonzero(ofold == f); trp = np.flatnonzero(ofold != f)
        tr, va = split_val(trp, 1); m = train(make, bf, tr, va, targets)
        pred[te] = predict(m, bf, te, targets)
        for j, c in enumerate(targets):
            comp = COMPS[c]; ok = te[np.isfinite(SIM["Y"][comp][te]) & ~SIM["ref"][te]]
            per_fold[comp].append(float(r2_score(SIM["Y"][comp][ok], pred[ok, j])))
        print(f"  {name:28s} fold {f} done [{time.time() - t0:.0f}s]", flush=True)
    res_ = {}
    for j, c in enumerate(targets):
        comp = COMPS[c]; ok = np.isfinite(SIM["Y"][comp]) & ~SIM["ref"]
        res_[comp] = dict(R2_pooled=float(r2_score(SIM["Y"][comp][ok], pred[ok, j])),
                          R2_fold_mean=float(np.mean(per_fold[comp])), R2_fold_std=float(np.std(per_fold[comp])), R2_folds=per_fold[comp])
    out[name] = res_
    print(f"  {name:28s} " + " ".join(f"{k} {v['R2_pooled']:.3f} ({v['R2_fold_mean']:.3f}±{v['R2_fold_std']:.3f})" for k, v in res_.items()), flush=True)
    json.dump(out, open("nn_results_5fold.json", "w"), indent=1, default=float)


for mode in ["raw", "residual"]:
    Xs, Ss = inputs("sim", mode, SIM["sys"], SIM["ref"]); Xt, St = torch.tensor(Xs), torch.tensor(Ss)
    bf = lambda b, Xt=Xt, St=St: (Xt[b], St[b])
    configs = [(f"CNN-MT-{mode}", [0, 1, 2, 3])] + ([(f"CNN-ST-{mode}-{COMPS[c]}", [c]) for c in range(4)] if mode == "residual" else [])
    for name, targets in configs:
        evaluate(name, lambda targets=targets: CNN(len(targets)), bf, targets)

H, A, M, T = node_features("sim", SIM["sys"], SIM["ref"], SIM["topo"])
Ht, At, Mt, Tt = map(torch.tensor, (H, A, M, T)); bfg = lambda b: (Ht[b], At[b], Mt[b], Tt[b])
for use_graph in [True, False]:
    evaluate("GNN" if use_graph else "NodeMLP(no graph)", lambda use_graph=use_graph: GNN(use_graph), bfg, [0, 1, 2, 3])
print(f"done {time.time() - t0:.0f}s")
