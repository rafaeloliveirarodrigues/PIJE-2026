"""03 - Matriz testada, robustez e teste agregado na AML. Uso: python 03_matriz_robustez.py <pasta originais> <pasta dados> <pasta resultados>"""
import sys, re, zipfile, unicodedata, numpy as np, pandas as pd
ORI, DAD, RES = sys.argv[1:4]
src = open(__file__.replace('03_matriz_robustez', '02_modelos'), encoding='utf-8').read().split('# 1. escolha')[0].replace("DAD, RES = sys.argv[1], sys.argv[2]; ", "")
exec(src)  # mesmas variaveis, divisao e modelos do script 02
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
BEST = 'hgb_0.05_15_60'
def cum(m, X, cols): p = m.predict_proba(X[cols]); return p[:, 1] + p[:, 2], p[:, 2]
def wil(k, n, z=1.96):
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n); return c - h, c + h
V = pd.read_parquet(DAD + '/previsoes_teste.parquet'); V['y'] = (V.alvo3 > 0).astype(int); V['z'] = (V.alvo3 == 2).astype(int); V['fr'] = V.frag.clip(upper=3)
L = []
for nv in 'BC':
    for d in ['agir', 'auditar', 'não prioritária']:
        for f in [0, 1, 2, 3, 'todas']:
            q = V[(V['dec_' + nv] == d) & ((V.fr == f) if f != 'todas' else True)]; n = len(q)
            r = dict(nivel=nv, decisao=d, fragilidades=f, n=n, pct_habitacoes=n / len(V))
            if n: r.update(abaixoC=q.y.mean(), abaixoC_inf=wil(q.y.sum(), n)[0], abaixoC_sup=wil(q.y.sum(), n)[1], EF=q.z.mean(), EF_inf=wil(q.z.sum(), n)[0], EF_sup=wil(q.z.sum(), n)[1], evidencia='suficiente' if n >= 30 else 'insuficiente')
            L.append(r)
pd.DataFrame(L).to_csv(RES + '/matriz.csv', index=False)
# por ano e freguesia do teste
R = []
for nm, g in list(V.groupby('ano')) + list(V.groupby('freguesia', observed=True)):
    R.append(dict(grupo=nm, n=len(g), pct_abaixoC=g.y.mean(), pct_EF=g.z.mean(), previsto_abaixoC=g.d_C.mean(), previsto_EF=g.e_C.mean(), auc_abaixoC=roc_auc_score(g.y, g.d_C), auc_EF=roc_auc_score(g.z, g.e_C), auditar=(g.dec_C == 'auditar').mean(), cobertura_abaixoC=(g.dec_C[g.y == 1] != 'não prioritária').mean(), cobertura_C_ou_melhor=(g.dec_C[g.y == 0] != 'agir').mean()))
pd.DataFrame(R).to_csv(RES + '/teste_por_grupo.csv', index=False)
# sensibilidade: treino sem 2015; e ilustracao da fuga de informacao com CO2
S = []; yd, ye = (te.alvo3 > 0).values, (te.alvo3 == 2).values
def reg(nome, tr_, cols, te_=te):
    m = fab(BEST, cols).fit(tr_[cols], tr_.alvo3); d, e = cum(m, te_, cols); S.append(dict(ensaio=nome, auc_abaixoC=roc_auc_score(yd, d), auc_EF=roc_auc_score(ye, e)))
reg('nível C, treino 2015-2020 (referência)', tr, C); reg('nível C, treino 2016-2020', tr[tr.ano >= 2016], C); reg('nível C sem equipamentos solares', tr, [c for c in C if 'solar' not in c]); reg('nível C sem área', tr, [c for c in C if c != 'area'])
g = pd.read_excel(ORI + '/CASCAIS_GENERAL_2014_2023_Building_Energy_Certificates.xlsx', sheet_name='CASCAIS_GENERAL_2014_2023'); g.columns = [c.strip() for c in g.columns]
co = pd.to_numeric(g.set_index(pd.to_numeric(g['ID Certificado']))['Emissões CO2'], errors='coerce'); T['co2'] = T.id.map(co); T['co2_m2'] = T.co2 / T.area
reg('ILUSTRAÇÃO DE FUGA: nível C + emissões de CO2 do próprio certificado', T[T.ano <= 2020], C + ['co2', 'co2_m2'], T[T.ano >= 2022])
pd.DataFrame(S).to_csv(RES + '/sensibilidade.csv', index=False)
# teste agregado AML: so variaveis comuns ao ficheiro nacional
PORT = [c for c in B if c not in ('area', 'freguesia')]
m = fab(BEST, PORT).fit(tr[PORT], tr.alvo3); d, e = cum(m, te, PORT); S.append(dict(ensaio='modelo portátil (sem freguesia, área e sistemas)', auc_abaixoC=roc_auc_score(yd, d), auc_EF=roc_auc_score(ye, e))); pd.DataFrame(S).to_csv(RES + '/sensibilidade.csv', index=False)
Z = zipfile.ZipFile(ORI + '/caracteristicas_edificios_portugal.zip'); Rz = 'Características_Edificios_Portugal/'
det = pd.read_csv(Z.open(Rz + 'Residenciais - Delhalhe.csv')); det.columns = ['id', 'distrito', 'concelho', 'freguesia', 'periodo', 'tipo', 'pisos', 'zi', 'zv']
sem = lambda s: unicodedata.normalize('NFD', s).encode('ascii', 'ignore').decode().upper().strip()
pub = pd.read_csv(DAD + '/aml_EF_publicado.csv'); pub['k'] = pub.concelho.map(sem); det['k'] = det.concelho.astype(str).map(sem)
print('id por ano em Cascais:\n', T.groupby('ano').id.quantile([.01, .5, .99]).unstack().astype(int))
corte = int(T.id[T.ano == 2023].quantile(.75)); print('corte de id (cerca de out. 2023):', corte)
a = det[det.k.isin(pub.k) & (det.id > corte) & (det.periodo != 'após 2021')].copy(); print('AML recentes', len(a), a.k.value_counts().to_dict())
novo = ['após 2006', 'entre 2006 a 2010', 'entre 2011 a 2013', 'entre 2014 a 2020']
a['periodo'] = a.periodo.where(~a.periodo.isin(novo), '2006 ou depois').replace({'anterior a 1918': 'até 1945', 'entre 1919 a 1945': 'até 1945'}).str.replace('entre ', '').str.replace(' a ', '-')
a['periodo_ord'] = a.periodo.map({p: i for i, p in enumerate(per)}).astype(float); a['pisos'] = a.pisos.where(a.pisos.between(1, 30))
s1 = open(__file__.replace('03_matriz_robustez', '01_dados'), encoding='utf-8').read(); blo = s1[s1.index('def ler(n):'):s1.index("for k, v in dict(parede=par")]
ns = dict(pd=pd, np=np, Z=Z, R=Rz, T=a); exec(blo, ns)
for k, v in dict(parede='par', caixilharia='cx', vidro='vd', cobertura='cob', pavimento='pav').items(): a[k] = a.id.map(ns[v]).fillna('sem registo')
for c in ['tipo', 'zv', 'parede', 'caixilharia', 'vidro', 'cobertura', 'pavimento']: a[c] = pd.Categorical(a[c], categories=T[c].cat.categories)
a['d'], a['e'] = cum(m, a, PORT); a['antiga'] = a.periodo_ord <= 4
q = a.groupby('k').agg(n_ficheiro=('id', 'size'), previsto_EF=('e', 'mean'), previsto_abaixoC=('d', 'mean'), pct_ate_1990=('antiga', 'mean')).reset_index().merge(pub, on='k').drop(columns='k'); q['previsto_EF'] *= 100
q.to_csv(RES + '/aml_previsto_publicado.csv', index=False); f = q[q.concelho != 'Cascais']
print(q.round(2).to_string()); print('Spearman sem Cascais', spearmanr(f.previsto_EF, f.pct_EF_publicada), 'só idade', spearmanr(f.pct_ate_1990, f.pct_EF_publicada), 'erro medio abs', abs(f.previsto_EF - f.pct_EF_publicada).mean(), 'referencia: media', abs(f.pct_EF_publicada - f.pct_EF_publicada.mean()).mean())
print(pd.DataFrame(L).round(3).to_string()); print(pd.DataFrame(R).round(3).to_string()); print(pd.DataFrame(S).round(3).to_string())
