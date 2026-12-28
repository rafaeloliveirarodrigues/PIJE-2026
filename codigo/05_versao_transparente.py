"""05 - Versao transparente (regressao logistica, nivel C) para a aplicacao. Uso: python 05_versao_transparente.py <dados> <resultados> <app/data>"""
import sys, json, numpy as np, pandas as pd, joblib
DAD, RES, OUT = sys.argv[1:4]; DADOS = DAD
exec(open(__file__.replace('05_versao_transparente', '02_modelos'), encoding='utf-8').read().split('# 1. escolha')[0].replace("DAD, RES = sys.argv[1], sys.argv[2]; ", ""))
m, kd, ke, cols = joblib.load(DAD + '/modelos.joblib')['C_logistica']; ct, lr = m[0], m[-1]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
def prob(X): p = m.predict_proba(X[cols]); return kd.predict_proba(lg(p[:, 1] + p[:, 2]))[:, 1], ke.predict_proba(lg(p[:, 2]))[:, 1]
k = [c for c in cols if c in cats]; n = [c for c in cols if c not in cats]; oh = ct.transformers_[0][1]; im, sc = ct.transformers_[1][1][0], ct.transformers_[1][1][1]
W = np.stack([lr.coef_[1] - lr.coef_[0], lr.coef_[2] - lr.coef_[0]]); b = np.array([lr.intercept_[1] - lr.intercept_[0], lr.intercept_[2] - lr.intercept_[0]])
cat = {}; i = 0
for c, vs in zip(k, oh.categories_):
    cat[c] = {str(v): [round(float(W[0, i + j]), 5), round(float(W[1, i + j]), 5)] for j, v in enumerate(vs)}; i += len(vs)
ind = [n[j] for j in im.indicator_.features_]; nomes = n + ['falta_' + c for c in ind]; w = W[:, i:] / sc.scale_; b = b - (W[:, i:] * sc.mean_ / sc.scale_).sum(axis=1)
num = {c: [round(float(w[0, j]), 6), round(float(w[1, j]), 6)] for j, c in enumerate(nomes)}; med = {c: float(im.statistics_[n.index(c)]) for c in ind}
cal = dict(abaixoC=[float(kd.coef_[0, 0]), float(kd.intercept_[0])], EF=[float(ke.coef_[0, 0]), float(ke.intercept_[0])])
dc, ec = prob(ca); d, e = prob(te); yc = (ca.alvo3 > 0).values; y, z = (te.alvo3 > 0).values.astype(int), (te.alvo3 == 2).values.astype(int)
qq = lambda s: np.sort(s)[max(int(np.floor(0.10 * (len(s) + 1))) - 1, 0)]
t1, t0 = float(qq(dc[yc])), float(1 - qq(1 - dc[~yc])); f = lambda p: np.where((p >= t1) & ~(p <= t0), 'agir', np.where((p <= t0) & ~(p >= t1), 'não prioritária', 'auditar')); dec = f(d); fr = te.frag.clip(upper=3).values
mz = []
for a in ['agir', 'auditar', 'não prioritária']:
    for g in [0, 1, 2, 3, 'todas']:
        s = (dec == a) & ((fr == g) if g != 'todas' else True); nn = int(s.sum()); mz.append(dict(decisao=a, fragilidades=str(g), n=nn, abaixoC=round(float(y[s].mean()), 3) if nn else None, EF=round(float(z[s].mean()), 3) if nn else None, suficiente=nn >= 30))
def cap(s, q): o = np.argsort(-s, kind='stable'); return z[o][:int(round(q * len(z)))].sum() / z.sum()
curva = pd.read_csv(RES + '/curva_orcamento.csv'); pts = [dict(visitas=int(q * 100), modelo=round(float(cap(e, q)), 3), antigo=round(float(np.interp(q, curva.fracao, curva.antigo)), 3)) for q in [.01, .02, .03, .05, .08, .10, .12, .15, .20, .25, .30, .35, .40, .45, .50]]
mod = dict(base=[round(float(v), 6) for v in b], categoricas=cat, numericas=num, mediana_se_falta=med, calibracao=cal, limites=dict(inclui_abaixoC=t1, inclui_C_ou_melhor=t0), periodos=per, mediana_pisos=float(im.statistics_[n.index('pisos')]))
json.dump(mod, open(OUT + '/modelo_transparente.json', 'w'), ensure_ascii=False, indent=0); json.dump(mz, open(OUT + '/matriz_transparente.json', 'w'), ensure_ascii=False); json.dump(pts, open(OUT + '/orcamento_transparente.json', 'w'))
C0 = json.load(open(OUT + '/casos_teste.json')); X = pd.DataFrame([c['entrada'] for c in C0])
for c in cats: X[c] = pd.Categorical(X[c], categories=T[c].cat.categories)
X['pisos'] = X.pisos.astype(float); p1, p2 = prob(X); D_ = f(p1)
json.dump([dict(entrada=C0[i]['entrada'], abaixoC=round(float(p1[i]), 6), EF=round(float(p2[i]), 6), decisao=str(D_[i])) for i in range(len(X))], open(OUT + '/casos_transparente.json', 'w'), ensure_ascii=False)
r = dict(auc_abaixoC=roc_auc_score(y, d), auc_EF=roc_auc_score(z, e), exatidao=accuracy_score(y, d >= .5), auditar=(dec == 'auditar').mean(), agir=(dec == 'agir').mean(), nao=(dec == 'não prioritária').mean(), cobertura_abaixoC=(dec[y == 1] != 'não prioritária').mean(), cobertura_C_ou_melhor=(dec[y == 0] != 'agir').mean(), captadas10=cap(e, .1), n_teste=len(y), n_EF=int(z.sum()), concordancia_com_boosting=(dec == pd.read_parquet(DAD + '/previsoes_teste.parquet').dec_C.values).mean())
json.dump({a: float(v) for a, v in r.items()}, open(RES + '/versao_transparente.json', 'w'), indent=1); pd.DataFrame(mz).to_csv(RES + '/matriz_transparente.csv', index=False)
print(json.dumps(r, default=float, indent=0)); print(pd.DataFrame(mz).to_string()); print(pts)
