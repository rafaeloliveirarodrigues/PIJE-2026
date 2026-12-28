"""06 - Analises acrescentadas depois da revisao externa. Uso: python 06_revisao.py <originais> <dados> <resultados>
Feitas ja com o teste final conhecido: sao exploratorias e nao mudam o modelo de referencia."""
import sys, json, numpy as np, pandas as pd, joblib
ORI, DAD, RES = sys.argv[1:4]
exec(open(__file__.replace('06_revisao', '02_modelos'), encoding='utf-8').read().split('# 1. escolha')[0].replace("DAD, RES = sys.argv[1], sys.argv[2]; ", ""))
BEST = json.load(open(RES + '/resumo.json'))['melhor']; mods = joblib.load(DAD + '/modelos.joblib'); K10 = 0.10
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
def cum(m, X, cols): p = m.predict_proba(X[cols]); return p[:, 1] + p[:, 2], p[:, 2]
def pr(key, X): m, kd, ke, cols = mods[key]; d, e = cum(m, X, cols); return kd.predict_proba(lg(d))[:, 1], ke.predict_proba(lg(e))[:, 1]
qq = lambda s: np.sort(s)[max(int(np.floor(0.10 * (len(s) + 1))) - 1, 0)]
def por100(z, e, f=K10): n = int(round(f * len(z))); return 100 * z[np.argsort(-e, kind='stable')[:n]].mean()
yy = lambda X: ((X.alvo3 > 0).values.astype(int), (X.alvo3 == 2).values.astype(int))
# 1. mudanca de regras a 1 de julho de 2021
g = pd.read_excel(ORI + '/CASCAIS_GENERAL_2014_2023_Building_Energy_Certificates.xlsx', sheet_name='CASCAIS_GENERAL_2014_2023'); g.columns = [c.strip() for c in g.columns]
en = g.set_index(pd.to_numeric(g['ID Certificado']))['Enquadramento']; T['enq'] = T.id.map(en)
a21 = T[T.ano == 2021].copy(); novo = a21.enq == '1º Certificado Energético'; velho = a21.enq.astype(str).str.startswith('Existente a')
ids = np.sort(a21.id.values); erro = [((a21.id[novo] < c).sum() + (a21.id[velho] >= c).sum()) for c in ids[::5]]; corte = int(ids[::5][int(np.argmin(erro))])
print('corte de id', corte, 'mal separados', min(erro), 'de', int(novo.sum() + velho.sum()))
antes = T[(T.ano < 2021) | ((T.ano == 2021) & (T.id < corte))]; s2 = T[(T.ano == 2021) & (T.id >= corte)]; a22, a23 = T[T.ano == 2022], T[T.ano == 2023]
def desenho(nome, tr_, ca_, tes, alg=BEST):
    m = fab(alg, C).fit(tr_[C], tr_.alvo3); d0, e0 = cum(m, ca_, C); y0, z0 = yy(ca_); kd = LogisticRegression(C=1e6).fit(lg(d0), y0); ke = LogisticRegression(C=1e6).fit(lg(e0), z0); p0 = kd.predict_proba(lg(d0))[:, 1]
    t1, t0 = qq(p0[y0 == 1]), 1 - qq(1 - p0[y0 == 0]); o = []
    for nt, X in tes.items():
        d, e = cum(m, X, C); d, e = kd.predict_proba(lg(d))[:, 1], ke.predict_proba(lg(e))[:, 1]; y, z = yy(X); i1, i0 = d >= t1, d <= t0
        o.append(dict(desenho=nome, teste=nt, n_treino=len(tr_), n_limiares=len(ca_), n_teste=len(X), auc_abaixoC=roc_auc_score(y, d), auc_EF=roc_auc_score(z, e), EF_em_100_visitas=por100(z, e), cobertura_abaixoC=i1[y == 1].mean(), cobertura_C_ou_melhor=i0[y == 0].mean(), auditar=1 - ((i1 & ~i0) | (i0 & ~i1)).mean(), lim_nao=t1, lim_agir=t0))
    return o
tt = {'2022': a22, '2023': a23, '2022-2023': te}; R = []
R += desenho('original: treino 2015-2020, limiares 2021', tr, ca, tt)
R += desenho('treino até junho de 2021, limiares 2.º semestre de 2021', antes, s2, tt)
R += desenho('treino 2015-2020, limiares só 2.º semestre de 2021', tr, s2, tt)
R += desenho('treino 2015-2020, limiares revistos com 2022', tr, a22, {'2023': a23})
R += desenho('treino até 2021, limiares revistos com 2022', T[T.ano <= 2021], a22, {'2023': a23})
R += desenho('só regras novas: treino 2.º sem. 2021, limiares 2022', s2, a22, {'2023': a23})
pd.DataFrame(R).to_csv(RES + '/revisao_regras_2021.csv', index=False)
# 2. respostas erradas ou "nao sei" (simulacao)
rng = np.random.default_rng(SEED); y, z = yy(te); eqs = [c for c in C if c.startswith('eq_')]; env5 = ['parede', 'caixilharia', 'vidro', 'cobertura', 'pavimento']; ns = {'parede': 'corrente, isolamento não indicado', 'caixilharia': 'sem registo', 'vidro': 'sem registo', 'cobertura': 'sem registo', 'pavimento': 'sem registo'}
lim = {}
for k in ['C', 'C_logistica']:
    p0, _ = pr(k, ca); y0, _ = yy(ca); lim[k] = (qq(p0[y0 == 1]), 1 - qq(1 - p0[y0 == 0]))
S = []
for modo in ['resposta errada', 'não sei']:
    for q in [0, .1, .2, .3, .5]:
        rs = {k: [] for k in lim}
        for r in range(1 if q == 0 else 20):
            X = te.copy()
            for c in env5:
                m_ = rng.random(len(X)) < q; v = X[c].astype(str).values.copy()
                if modo == 'não sei': v[m_] = ns[c]
                else:
                    f = tr[c].astype(str).value_counts(normalize=True)
                    for a in np.unique(v[m_]):
                        w = m_ & (te[c].astype(str).values == a); h = f.drop(a, errors='ignore'); v[w] = rng.choice(h.index.values, w.sum(), p=(h / h.sum()).values)
                X[c] = pd.Categorical(v, categories=T[c].cat.categories)
            m_ = rng.random(len(X)) < q
            if modo == 'não sei': X.loc[m_, eqs] = 0
            else: X.loc[m_, eqs] = tr[eqs].sample(int(m_.sum()), replace=True, random_state=int(rng.integers(1e9))).values
            for k in lim:
                d, e = pr(k, X); t1, t0 = lim[k]; ag, nao = (d >= t1) & (d > t0), (d < t1) & (d <= t0)
                rs[k].append((roc_auc_score(y, d), por100(z, e), y[ag].mean(), y[nao].mean(), 1 - ag.mean() - nao.mean()))
        for k, v in rs.items(): a = np.array(v); S.append(dict(modo=modo, fracao=q, modelo='referência' if k == 'C' else 'aplicação', auc_abaixoC=a[:, 0].mean(), EF_em_100_visitas=a[:, 1].mean(), dp=a[:, 1].std(ddof=1) if len(a) > 1 else 0, abaixoC_em_agir=a[:, 2].mean(), abaixoC_em_nao=a[:, 3].mean(), auditar=a[:, 4].mean()))
pd.DataFrame(S).to_csv(RES + '/revisao_respostas.csv', index=False)
# 3. duas fases: registo para todas, questionario so para uma parte
cod, _ = pd.factorize(te.perfil); idx = [np.where(cod == i)[0] for i in range(cod.max() + 1)]; amo = [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))]) for _ in range(1000)]
E = {'A': pr('A', te)[1], 'C': pr('C', te)[1], 'C_logistica': pr('C_logistica', te)[1], 'A_logistica': pr('A_logistica', te)[1]}
def fases(z, ea, ec, m):
    n = len(z); q = np.argsort(-ea, kind='stable')[:int(round(m * n))]; v = q[np.argsort(-ec[q], kind='stable')[:int(round(K10 * n))]]; return 100 * z[v].mean()
F = []
for nome, a, c in [('referência', 'A', 'C'), ('aplicação', 'A_logistica', 'C_logistica'), ('mista: referência no 1.º momento, aplicação no 2.º', 'A', 'C_logistica')]:
    for m in [.10, .20, .30, .40, .50, .75, 1.0]: b = [fases(z[s], E[a][s], E[c][s], m) for s in amo]; F.append(dict(modelo=nome, questionarios=m, EF_em_100_visitas=fases(z, E[a], E[c], m), ic_inf=np.percentile(b, 2.5), ic_sup=np.percentile(b, 97.5)))
pd.DataFrame(F).to_csv(RES + '/revisao_duas_fases.csv', index=False)
# 4. isolamento da parede: existe, nao existe, desconhecido
d, e = pr('C', te); t1, t0 = lim['C']; dec = np.where((d >= t1) & (d > t0), 'agir', np.where((d < t1) & (d <= t0), 'não prioritária', 'auditar')); W = []
gr = te.parede.astype(str).map({'com isolamento': '1. existe', 'dupla sem isolamento': '2. não existe', 'simples sem isolamento': '2. não existe'}).fillna('3. desconhecido').values
for n_ in np.unique(gr): s = gr == n_; W.append(dict(isolamento_parede=n_, n=int(s.sum()), pct=s.mean(), abaixoC=y[s].mean(), EF=z[s].mean(), agir=(dec[s] == 'agir').mean(), auditar=(dec[s] == 'auditar').mean(), nao=(dec[s] == 'não prioritária').mean(), auc_abaixoC=roc_auc_score(y[s], d[s])))
pd.DataFrame(W).to_csv(RES + '/revisao_isolamento.csv', index=False)
print(pd.DataFrame(R).round(3).to_string()); print(pd.DataFrame(S).round(3).to_string()); print(pd.DataFrame(F).round(3).to_string()); print(pd.DataFrame(W).round(3).to_string())
m = mods['C'][0]; print('iterações', m.n_iter_); print({k: (float(v[1].coef_[0, 0]), float(v[1].intercept_[0]), float(v[2].coef_[0, 0]), float(v[2].intercept_[0])) for k, v in mods.items() if k in ('C', 'C_logistica')}); print('limiares', lim)
