"""04 - Exporta os ficheiros JSON da aplicacao. Uso: python 04_exportar.py <pasta dados> <pasta resultados> <pasta app/data>"""
import sys, json, numpy as np, pandas as pd, joblib, datetime
DAD, RES, OUT = sys.argv[1:4]
T = pd.read_parquet(DAD + '/cascais_analitico.parquet'); m, kd, ke, cols = joblib.load(DAD + '/modelos.joblib')['C']
rs = json.load(open(RES + '/resumo.json')); pre = m._preprocessor; enc = pre.named_transformers_['encoder']; cats = [c for c in cols if c in ['freguesia', 'tipo', 'zv', 'parede', 'caixilharia', 'vidro', 'cobertura', 'pavimento']]; nums = [c for c in cols if c not in cats]
trees = []
for it in m._predictors:
    linha = []
    for p in it:
        no = []
        for n in p.nodes:
            if n['is_leaf']: no.append([round(float(n['value']), 7)])
            elif n['is_categorical']:
                b = p.raw_left_cat_bitsets[n['bitset_idx']]; no.append([int(n['feature_idx']), [i for i in range(256) if (b[i // 32] >> (i % 32)) & 1], int(n['left']), int(n['right']), int(n['missing_go_to_left'])])
            else: no.append([int(n['feature_idx']), float(n['num_threshold']), int(n['left']), int(n['right']), int(n['missing_go_to_left'])])
        linha.append(no)
    trees.append(linha)
mod = dict(nota='Gradient boosting de tres resultados (0: A+ a C; 1: D; 2: E ou F). No interno: [variavel, limiar ou lista de categorias, esquerda, direita, em falta vai a esquerda]. Folha: [valor].',
    categoricas={c: list(map(str, k)) for c, k in zip(cats, enc.categories_)}, variaveis=cats + nums, base=[float(v) for v in np.ravel(m._baseline_prediction)], arvores=trees,
    calibracao=dict(abaixoC=[float(kd.coef_[0, 0]), float(kd.intercept_[0])], EF=[float(ke.coef_[0, 0]), float(ke.intercept_[0])]), limites=dict(inclui_abaixoC=rs['limites']['C'][0], inclui_C_ou_melhor=rs['limites']['C'][1]),
    periodos=['até 1945', '1946-1960', '1961-1970', '1971-1980', '1981-1990', '1991-1995', '1996-2000', '2001-2005', '2006 ou depois'])
json.dump(mod, open(OUT + '/modelo.json', 'w'), ensure_ascii=False, separators=(',', ':'))
rng = np.random.default_rng(7); X = pd.DataFrame({c: rng.choice(mod['categoricas'][c], 300) for c in cats})
X['periodo_ord'] = rng.integers(0, 9, 300).astype(float); X['pisos'] = np.where(rng.random(300) < .1, np.nan, rng.integers(1, 15, 300)); X['area'] = rng.integers(25, 350, 300).astype(float)
eq = [c for c in cols if c.startswith('eq_')]
for c in eq: X[c] = (rng.random(300) < .25).astype(int)
X.loc[X[eq[:-1]].sum(axis=1) > 0, 'eq_nenhum registado'] = 0
for c in cats: X[c] = pd.Categorical(X[c], categories=mod['categoricas'][c])
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
p = m.predict_proba(X[cols]); d = kd.predict_proba(lg(p[:, 1] + p[:, 2]))[:, 1]; e = ke.predict_proba(lg(p[:, 2]))[:, 1]; t1, t0 = rs['limites']['C']
casos = [dict(entrada={c: (None if (not isinstance(v, str) and pd.isna(v)) else (v if isinstance(v, str) else float(v))) for c, v in r.items()}, abaixoC=float(d[i]), EF=float(e[i]), decisao='agir' if d[i] > t0 and d[i] >= t1 else ('não prioritária' if d[i] < t1 and d[i] <= t0 else 'auditar')) for i, r in enumerate(X[cols].to_dict('records'))]
json.dump(casos, open(OUT + '/casos_teste.json', 'w'), ensure_ascii=False, separators=(',', ':'))
M = pd.read_csv(RES + '/matriz.csv'); M = M[M.nivel == 'C'].drop(columns='nivel'); json.dump(json.loads(M.to_json(orient='records', force_ascii=False)), open(OUT + '/matriz.json', 'w'), ensure_ascii=False)
q = pd.read_csv(RES + '/curva_orcamento.csv')[['fracao', 'A', 'B', 'C', 'antigo', 'fragilidades']].round(4); json.dump(dict(n_teste=rs['n_teste'], n_EF=int(round(rs['pct_EF_teste'] * rs['n_teste'])), pontos=q.to_dict('records')), open(OUT + '/orcamento.json', 'w'))
T['y'] = T.alvo3 > 0; T['z'] = T.alvo3 == 2; fr = []; tf = pd.read_csv(RES + '/teste_por_grupo.csv')
for f, g in T.groupby('freguesia'):
    fr.append(dict(freguesia=f, n=len(g), abaixoC=round(g.y.mean(), 4), EF=round(g.z.mean(), 4), classes={c: int((g.classe == c).sum()) for c in ['A+', 'A', 'B', 'B-', 'C', 'D', 'E', 'F']}, vidro_simples=round((g.vidro == 'simples').sum() / (g.vidro.isin(['simples', 'duplo ou triplo'])).sum(), 4), ate_1990=round(g.periodo.isin(['até 1945', '1946-1960', '1961-1970', '1971-1980', '1981-1990']).mean(), 4), zona_verao_mais_comum=g.zv.mode()[0], pct_dessa_zona=round((g.zv == g.zv.mode()[0]).mean(), 4), auc_teste=round(float(tf.auc_abaixoC[tf.grupo == f].iloc[0]), 3)))
json.dump(fr, open(OUT + '/freguesias.json', 'w'), ensure_ascii=False, indent=1)
t = pd.read_csv(RES + '/teste_final.csv').set_index(['modelo', 'medida']).valor; ab = pd.read_csv(RES + '/abstencao.csv').set_index('nivel').loc['C']
json.dump(dict(gerado=datetime.date.today().isoformat(), n_treino=rs['n_treino'], n_calibracao=rs['n_calibracao'], n_teste=rs['n_teste'], anos_treino='2015-2020', ano_calibracao=2021, anos_teste='2022-2023', auc_abaixoC=round(t['C', 'auc_abaixoC'], 3), auc_EF=round(t['C', 'auc_EF'], 3), exatidao=round(t['C', 'exatidao'], 3), maioritaria=round(t['maioritaria', 'exatidao'], 3), pct_auditar=round(ab.auditar, 3),
    fontes=['LNEG (2026). Certificados energéticos de Cascais 2014-2023. Zenodo, 10.5281/zenodo.25011844, CC BY 4.0.', 'ADENE / SCE (2026). Caracterização do edificado.', 'DGT. Carta Administrativa Oficial de Portugal.'],
    limites=['Só habitações existentes com certificado, em Cascais.', 'A unidade é o certificado, normalmente uma fração.', 'Não substitui o certificado energético nem a visita de um perito.', 'Não estima poupanças.']), open(OUT + '/meta.json', 'w'), ensure_ascii=False, indent=1)
print(len(trees), 'iteracoes', cats, nums)
