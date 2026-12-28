"""02 - Treina, escolhe, calibra e testa. Uso: python 02_modelos.py <pasta dados> <pasta resultados>"""
import sys, json, warnings, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score, brier_score_loss
import joblib
warnings.filterwarnings('ignore')
DAD, RES = sys.argv[1], sys.argv[2]; SEED = 42
T = pd.read_parquet(DAD + '/cascais_analitico.parquet')
per = ['até 1945', '1946-1960', '1961-1970', '1971-1980', '1981-1990', '1991-1995', '1996-2000', '2001-2005', '2006 ou depois']
T['periodo_ord'] = T.periodo.map({p: i for i, p in enumerate(per)}).astype(float)
cats = ['freguesia', 'tipo', 'zv', 'parede', 'caixilharia', 'vidro', 'cobertura', 'pavimento']
for c in cats: T[c] = pd.Categorical(T[c].fillna('sem registo'))
A = ['freguesia', 'periodo_ord', 'tipo', 'pisos', 'zv', 'area']
B = A + ['parede', 'caixilharia', 'vidro', 'cobertura', 'pavimento']
C = B + [c for c in T if c.startswith('eq_')]
D = C + ['r_parede', 'r_janela', 'r_cobertura', 'r_pavimento']
NIV = dict(A=A, B=B, C=C, D=D)
T['frag'] = (T.vidro == 'simples').astype(int) + T.parede.isin(['dupla sem isolamento', 'simples sem isolamento']).astype(int) + (T.cobertura == 'sem isolamento').astype(int) + (T.pavimento == 'sem isolamento').astype(int)
T['velho'] = -T.periodo_ord
tr, ca, te = T[T.ano <= 2020], T[T.ano == 2021], T[T.ano >= 2022]
def lin(cols, m):
    k = [c for c in cols if c in cats]; n = [c for c in cols if c not in cats]
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'), k), (make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), n)), m)
def fab(nome, cols):
    if nome == 'logistica': return lin(cols, LogisticRegression(max_iter=2000, C=1.0))
    if nome.startswith('floresta'): return lin(cols, RandomForestClassifier(400, min_samples_leaf=int(nome.split('_')[1]), n_jobs=4, random_state=SEED))
    _, lr, fol, msl = nome.split('_')
    return HGB(learning_rate=float(lr), max_leaf_nodes=int(fol), min_samples_leaf=int(msl), max_iter=400, early_stopping=True, validation_fraction=0.12, n_iter_no_change=20, l2_regularization=1.0, categorical_features='from_dtype', random_state=SEED)
cand = ['logistica', 'floresta_5', 'floresta_20', 'hgb_0.05_15_20', 'hgb_0.05_31_20', 'hgb_0.05_15_60', 'hgb_0.03_31_60', 'hgb_0.05_63_60']
# 1. escolha, so em 2015-2020
linhas = []
for nome in cand:
    v = []
    for a, b in GroupKFold(5).split(tr, tr.alvo3, tr.perfil):
        m = fab(nome, C).fit(tr.iloc[a][C], tr.iloc[a].alvo3); v.append(log_loss(tr.iloc[b].alvo3, m.predict_proba(tr.iloc[b][C]), labels=[0, 1, 2]))
    linhas.append(dict(modelo=nome, log_loss=np.mean(v), dp=np.std(v, ddof=1))); print(linhas[-1], flush=True)
sel = pd.DataFrame(linhas).sort_values('log_loss'); sel.to_csv(RES + '/escolha_modelo.csv', index=False); best = sel.modelo.iloc[0]
best_hgb = sel[sel.modelo.str.startswith('hgb')].modelo.iloc[0]
# 2. modelos finais por nivel, calibrados em 2021
def cum(m, X, cols): p = m.predict_proba(X[cols]); return p[:, 1] + p[:, 2], p[:, 2]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
prev, mods = {}, {}
for nv, cols in NIV.items():
    for alg in dict.fromkeys([best, 'logistica']):
        m = fab(alg, cols).fit(tr[cols], tr.alvo3); d0, e0 = cum(m, ca, cols)
        kd = LogisticRegression(C=1e6).fit(lg(d0), ca.alvo3 > 0); ke = LogisticRegression(C=1e6).fit(lg(e0), ca.alvo3 == 2)
        d1, e1 = cum(m, te, cols); key = nv if alg == best else nv + '_logistica'
        prev[key] = dict(d_bruto=d1, e_bruto=e1, d=kd.predict_proba(lg(d1))[:, 1], e=ke.predict_proba(lg(e1))[:, 1], d_cal=kd.predict_proba(lg(d0))[:, 1], e_cal=ke.predict_proba(lg(e0))[:, 1]); mods[key] = (m, kd, ke, cols)
joblib.dump(mods, DAD + '/modelos.joblib')
tab = tr.groupby(['periodo_ord', 'tipo'], observed=True).alvo3.agg(d=lambda s: (s > 0).mean(), e=lambda s: (s == 2).mean())
j = te[['periodo_ord', 'tipo']].merge(tab.reset_index(), how='left', on=['periodo_ord', 'tipo'])
prev['tabela'] = dict(d=j.d.fillna((tr.alvo3 > 0).mean()).values, e=j.e.fillna((tr.alvo3 == 2).mean()).values)
prev['antigo'] = dict(d=te.velho.values, e=te.velho.values)
fr = (te.frag * 100 + te.velho).values; prev['fragilidades'] = dict(d=fr, e=fr)
yd, ye = (te.alvo3 > 0).values.astype(int), (te.alvo3 == 2).values.astype(int)
prob = [k for k in prev if k not in ('antigo', 'fragilidades')]
def ece(y, p, n=10):
    q = pd.qcut(pd.Series(p).rank(method='first'), n, labels=False); return sum(abs(y[q == i].mean() - p[q == i].mean()) * (q == i).mean() for i in range(n))
def captura(y, s, k):
    n = k * len(y); o = np.argsort(-s, kind='stable'); ss, yy = s[o], y[o]; u, ini, cnt = np.unique(-ss, return_index=True, return_counts=True)
    ac = np.add.reduceat(yy, ini).astype(float); usa = np.clip(n - ini, 0, cnt); return (ac * usa / cnt).sum()
K = [0.05, 0.10, 0.20, 0.30]
def medidas(yd, ye, P, k):
    r = dict(auc_abaixoC=roc_auc_score(yd, P['d']), auc_EF=roc_auc_score(ye, P['e']))
    if k in prob:
        h = (P['d'] >= 0.5).astype(int); r.update(exatidao=accuracy_score(yd, h), exatidao_eq=balanced_accuracy_score(yd, h), recall_abaixoC=recall_score(yd, h), recall_C_ou_melhor=recall_score(yd, h, pos_label=0), brier=brier_score_loss(yd, P['d']), ece=ece(yd, P['d']), brier_EF=brier_score_loss(ye, P['e']), ece_EF=ece(ye, P['e']))
    for q in K: c = captura(ye, P['e'], q); r[f'EF_captadas_{int(q*100)}'] = c / ye.sum(); r[f'EF_precisao_{int(q*100)}'] = c / (q * len(ye))
    return r
pt = {k: medidas(yd, ye, P, k) for k, P in prev.items()}
rng = np.random.default_rng(SEED); cod, _ = pd.factorize(te.perfil); idx = [np.where(cod == i)[0] for i in range(cod.max() + 1)]
boot = {k: [] for k in prev}
for b in range(1000):
    s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
    for k, P in prev.items(): boot[k].append(medidas(yd[s], ye[s], {q: v[s] for q, v in P.items() if q in ('d', 'e')}, k))
    if b % 200 == 0: print('bootstrap', b, flush=True)
boot = {k: pd.DataFrame(v) for k, v in boot.items()}; out = []
for k in prev:
    for m, v in pt[k].items(): lo, hi = np.percentile(boot[k][m], [2.5, 97.5]); out.append(dict(modelo=k, medida=m, valor=v, ic_inf=lo, ic_sup=hi))
base = max(yd.mean(), 1 - yd.mean()); out.append(dict(modelo='maioritaria', medida='exatidao', valor=base, ic_inf=np.nan, ic_sup=np.nan))
out = [r for r in out if not (r['modelo'] == 'tabela' and r['medida'].startswith('ece'))]  # muitos empates: o erro por decis depende da ordem das linhas
pd.DataFrame(out).to_csv(RES + '/teste_final.csv', index=False)
dif = []
for a, b in [('A', 'antigo'), ('B', 'antigo'), ('C', 'antigo'), ('B', 'fragilidades'), ('C', 'fragilidades'), ('B', 'A'), ('C', 'B'), ('D', 'C'), ('C', 'tabela'), ('C', 'C_logistica')]:
    if a in pt and b in pt:
        for m in ['auc_abaixoC', 'auc_EF', 'EF_captadas_5', 'EF_captadas_10', 'EF_captadas_20', 'EF_captadas_30']:
            x = boot[a][m] - boot[b][m]; dif.append(dict(comparacao=f'{a} - {b}', medida=m, diferenca=pt[a][m] - pt[b][m], ic_inf=np.percentile(x, 2.5), ic_sup=np.percentile(x, 97.5)))
pd.DataFrame(dif).to_csv(RES + '/diferencas.csv', index=False)
q = np.r_[np.arange(0.01, 0.51, 0.01), np.arange(0.55, 1.01, 0.05)]
pd.DataFrame([dict(fracao=f, **{k: captura(ye, prev[k]['e'], f) / ye.sum() for k in ['A', 'B', 'C', 'D', 'antigo', 'tabela', 'fragilidades']}) for f in q]).to_csv(RES + '/curva_orcamento.csv', index=False)
pd.DataFrame([dict(modelo=k, alvo=nm, medida=m, bruto=f(y, prev[k][c + '_bruto']), calibrado=f(y, prev[k][c])) for k in ['A', 'B', 'C', 'D'] for nm, y, c in [('abaixo de C', yd, 'd'), ('E ou F', ye, 'e')] for m, f in [('brier', brier_score_loss), ('ece', ece)]]).to_csv(RES + '/calibracao.csv', index=False)
P_ = te[['ano', 'classe', 'alvo3', 'freguesia', 'periodo', 'tipo', 'frag', 'perfil']].reset_index(drop=True)
for k in prob: P_['d_' + k], P_['e_' + k] = prev[k]['d'], prev[k]['e']
P_.to_parquet(DAD + '/previsoes_teste.parquet')
# 3. abstencao conforme por classe
yc = (ca.alvo3 > 0).values; cf = []; lim = {}
for k in ['A', 'B', 'C', 'D']:
    pc, p = prev[k]['d_cal'], prev[k]['d']
    qq = lambda s: np.sort(s)[max(int(np.floor(0.10 * (len(s) + 1))) - 1, 0)]
    t1, t0 = qq(pc[yc]), 1 - qq(1 - pc[~yc]); lim[k] = (t1, t0); in1, in0 = p >= t1, p <= t0
    dec = np.where(in1 & ~in0, 'agir', np.where(in0 & ~in1, 'não prioritária', 'auditar')); P_['dec_' + k] = dec
    cf.append(dict(nivel=k, lim_inclui_abaixoC=t1, lim_inclui_C_ou_melhor=t0, cobertura_abaixoC=in1[yd == 1].mean(), cobertura_C_ou_melhor=in0[yd == 0].mean(), auditar=(dec == 'auditar').mean(), agir=(dec == 'agir').mean(), nao_prior=(dec == 'não prioritária').mean(), abaixoC_em_agir=yd[dec == 'agir'].mean(), abaixoC_em_nao=yd[dec == 'não prioritária'].mean(), abaixoC_em_auditar=yd[dec == 'auditar'].mean(), EF_em_agir=ye[dec == 'agir'].mean(), EF_em_nao=ye[dec == 'não prioritária'].mean(), n=len(p)))
pd.DataFrame(cf).to_csv(RES + '/abstencao.csv', index=False); P_.to_parquet(DAD + '/previsoes_teste.parquet')
# 4. outras validacoes, 2015-2021
dv = T[T.ano <= 2021]; ov = []
def aval(nome, nv, parts):
    p = np.full((len(dv), 2), np.nan)
    for a, b in parts: m = fab(best, NIV[nv]).fit(dv.iloc[a][NIV[nv]], dv.iloc[a].alvo3); p[b] = np.c_[cum(m, dv.iloc[b], NIV[nv])]
    y, z = (dv.alvo3 > 0).values, (dv.alvo3 == 2).values
    r = dict(validacao=nome, nivel=nv, auc_abaixoC=roc_auc_score(y, p[:, 0]), auc_EF=roc_auc_score(z, p[:, 1]), exatidao_eq=balanced_accuracy_score(y, p[:, 0] >= .5), EF_captadas_10=captura(z.astype(int), p[:, 1], .1) / z.sum()); ov.append(r); print(r, flush=True); return p
for nv in 'ABCD':
    aval('aleatória', nv, StratifiedKFold(5, shuffle=True, random_state=SEED).split(dv, dv.alvo3)); aval('perfis separados', nv, GroupKFold(5).split(dv, dv.alvo3, dv.perfil))
fz = []
for nv in 'ABC':
    p = aval('freguesia de fora', nv, [(np.where(dv.freguesia != f)[0], np.where(dv.freguesia == f)[0]) for f in dv.freguesia.cat.categories])
    for f in dv.freguesia.cat.categories:
        k = (dv.freguesia == f).values; fz.append(dict(nivel=nv, freguesia=f, n=k.sum(), auc_abaixoC=roc_auc_score(dv.alvo3[k] > 0, p[k, 0]), auc_EF=roc_auc_score(dv.alvo3[k] == 2, p[k, 1])))
pd.DataFrame(ov).to_csv(RES + '/outras_validacoes.csv', index=False); pd.DataFrame(fz).to_csv(RES + '/freguesia_de_fora.csv', index=False)
# 5. importancia por permutacao no teste, nivel C
blocos = {'freguesia': ['freguesia'], 'período de construção': ['periodo_ord'], 'tipo e pisos': ['tipo', 'pisos'], 'zona climática': ['zv'], 'área útil': ['area'], 'paredes': ['parede'], 'janelas': ['caixilharia', 'vidro'], 'cobertura': ['cobertura'], 'pavimento': ['pavimento'], 'sistemas': [c for c in C if c.startswith('eq_')]}
m = mods['C'][0]; d0, e0 = cum(m, te, C); im = []
for nb, cs in blocos.items():
    v = []
    for r in range(10): X = te[C].copy(); o = rng.permutation(len(X)); X[cs] = X[cs].iloc[o].set_axis(X.index); d1, e1 = cum(m, X, C); v.append((roc_auc_score(yd, d0) - roc_auc_score(yd, d1), roc_auc_score(ye, e0) - roc_auc_score(ye, e1)))
    v = np.array(v); im.append(dict(bloco=nb, queda_auc_abaixoC=v[:, 0].mean(), dp=v[:, 0].std(ddof=1), queda_auc_EF=v[:, 1].mean(), dp_EF=v[:, 1].std(ddof=1)))
pd.DataFrame(im).sort_values('queda_auc_abaixoC', ascending=False).to_csv(RES + '/importancia.csv', index=False)
# 6. associacoes ajustadas
T['pb'] = pd.cut(T.pisos, [0, 1, 2, 4, 7, 40]).astype(str); T['ab'] = pd.qcut(T.area, 5, labels=False); T['an'] = pd.cut(T.ano, [0, 2015, 2020, 2023]).astype(str); T['y'] = (T.alvo3 > 0).astype(int)
par = {'vidro simples em vez de duplo': ('vidro', ['simples'], ['duplo ou triplo']), 'parede sem isolamento em vez de com': ('parede', ['dupla sem isolamento', 'simples sem isolamento'], ['com isolamento']), 'cobertura sem isolamento em vez de com': ('cobertura', ['sem isolamento'], ['com isolamento']), 'sem painel solar térmico em vez de com': ('eq_AQS:Painel solar térmico', [0], [1])}
as_ = []
for nm, (v, a, b) in par.items():
    x = T[T[v].isin(a + b)].assign(g=lambda q: q[v].isin(a).astype(int)); s = x.groupby(['freguesia', 'periodo', 'tipo', 'pb', 'ab', 'an', 'g'], observed=True).y.agg(['sum', 'size']).unstack('g').dropna()
    w = s['size'].sum(axis=1).values; df = (s['sum'][1] / s['size'][1] - s['sum'][0] / s['size'][0]).values; bt = [np.average(df[i], weights=w[i]) for i in (rng.integers(0, len(w), len(w)) for _ in range(1000))]
    as_.append(dict(caracteristica=nm, diferenca_bruta=x.y[x.g == 1].mean() - x.y[x.g == 0].mean(), diferenca_ajustada=np.average(df, weights=w), ic_inf=np.percentile(bt, 2.5), ic_sup=np.percentile(bt, 97.5), estratos=len(w), n=int(w.sum()), n_total=len(x)))
pd.DataFrame(as_).to_csv(RES + '/associacoes_ajustadas.csv', index=False)
json.dump(dict(melhor=best, n_treino=len(tr), n_calibracao=len(ca), n_teste=len(te), perfis_teste=len(idx), pct_abaixoC_teste=yd.mean(), pct_EF_teste=ye.mean(), pct_abaixoC_treino=(tr.alvo3 > 0).mean(), limites={k: list(map(float, v)) for k, v in lim.items()}), open(RES + '/resumo.json', 'w'), ensure_ascii=False, indent=1)
print('FIM')
