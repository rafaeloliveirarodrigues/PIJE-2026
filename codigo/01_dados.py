"""01 - Prepara a tabela analitica de Cascais. Uso: python 01_dados.py <pasta com os dois ficheiros> <pasta de saida>"""
import sys, zipfile, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
R = 'Características_Edificios_Portugal/'
g = pd.read_excel(D + '/CASCAIS_GENERAL_2014_2023_Building_Energy_Certificates.xlsx', sheet_name=None)
eq = g['CASCAIS_EQUIPMENTS_2014_2023'].copy(); g = g['CASCAIS_GENERAL_2014_2023'].copy()
g.columns = [c.strip() for c in g.columns]
g['id'] = pd.to_numeric(g['ID Certificado'])
Z = zipfile.ZipFile(D + '/caracteristicas_edificios_portugal.zip')
det = pd.read_csv(Z.open(R + 'Residenciais - Delhalhe.csv'))
det.columns = ['id', 'distrito', 'concelho', 'freguesia', 'periodo', 'tipo', 'pisos', 'zi', 'zv']
fluxo = [('Todos os certificados', len(g))]
def passo(d, m, nome):
    d = d[m]; fluxo.append((nome, len(d))); return d
d = passo(g, g['Tipo de Edifício'] == 'Habitação', 'Habitação')
d = passo(d, d['Tipo de documento'] == 'Certificado', 'Certificado definitivo')
d = passo(d, d['Contexto'] == 'Existente', 'Contexto existente')
d = d.merge(det, on='id'); fluxo.append(('Presente nos dois ficheiros', len(d)))
f = d['Freguesia Fiscal'].str.strip().replace({'CASCAIS': 'CASCAIS E ESTORIL', 'ESTORIL': 'CASCAIS E ESTORIL', 'CARCAVELOS': 'CARCAVELOS E PAREDE', 'PAREDE': 'CARCAVELOS E PAREDE'})
d = d.assign(freg=f); d = passo(d, d.freg.isin(['CASCAIS E ESTORIL', 'CARCAVELOS E PAREDE', 'S. DOMINGOS DE RANA', 'ALCABIDECHE']), 'Freguesia de Cascais')
d['area'] = pd.to_numeric(d['Área útil de Pavimento'], errors='coerce'); d = passo(d, d.area >= 10, 'Área útil de pelo menos 10 m2')
d = passo(d, d.Ano >= 2015, 'Emitido em 2015-2023')
pd.DataFrame(fluxo, columns=['etapa', 'n']).to_csv(OUT + '/fluxo_amostra.csv', index=False)
novo = ['após 2006', 'entre 2006 a 2010', 'entre 2011 a 2013', 'entre 2014 a 2020', 'após 2021']
d['periodo'] = d.periodo.where(~d.periodo.isin(novo), '2006 ou depois').replace({'anterior a 1918': 'até 1945', 'entre 1919 a 1945': 'até 1945'})
d['periodo'] = d.periodo.str.replace('entre ', '').str.replace(' a ', '-')
d['pisos'] = d.pisos.where((d.pisos >= 1) & (d.pisos <= 30))
T = pd.DataFrame({'id': d.id, 'ano': d.Ano, 'classe': d['Classe Energética'].str.strip(), 'freguesia': d.freg, 'periodo': d.periodo, 'tipo': d.tipo, 'pisos': d.pisos, 'zv': d.zv, 'area': d.area})
def ler(n):
    p = [c[c.iloc[:, 0].isin(set(T.id))] for c in pd.read_csv(Z.open(R + n), chunksize=400000, na_values='NULL', low_memory=False)]
    e = pd.concat(p); return e.rename(columns={e.columns[0]: 'id'})
def dominante(e, cat, a):
    e = e.assign(_a=pd.to_numeric(e[a], errors='coerce').clip(lower=0).fillna(0))
    s = e.groupby(['id', cat])._a.sum().reset_index().sort_values(['id', '_a', cat], ascending=[True, False, True])
    return s.drop_duplicates('id').set_index('id')[cat], e.groupby('id')._a.sum()
p = ler('Residenciais - Envolventes Paredes.csv'); s = p.Solucao_implementada
p['c'] = np.select([s.str.contains('com isolamento'), s.str.contains('rebocadas'), s.str.contains('dupla sem'), s.str.contains('sem isolamento')], ['com isolamento', 'corrente, isolamento não indicado', 'dupla sem isolamento', 'simples sem isolamento'], 'pedra ou outra sem isolamento indicado')
par, apar = dominante(p, 'c', 'Area_Total_Envolvente')
j = ler('Residenciais - Envidraçados.csv'); s = j['Tipo de Solução']
j['cx'] = np.select([s.str.contains('sem corte'), s.str.contains('com corte'), s.str.contains('madeira'), s.str.contains('plástica')], ['metálica sem corte térmico', 'metálica com corte térmico', 'madeira', 'plástica'], 'outra')
j['vd'] = np.select([s.str.contains('simples'), s.str.contains('duplo'), s.str.contains('triplo')], ['simples', 'duplo ou triplo', 'duplo ou triplo'], 'outro')
cx, ajan = dominante(j, 'cx', 'Área Total do Vão'); vd, _ = dominante(j, 'vd', 'Área Total do Vão')
def iso(n):
    e = ler(n); e['c'] = np.where(e.Solucao_implementada.str.contains('com  ?isolamento', na=False), 'com isolamento', 'sem isolamento'); return dominante(e, 'c', 'Area_Total_Envolvente')
cob, acob = iso('Residenciais - Envolventes Coberturas.csv'); pav, apav = iso('Residenciais - Envolventes Pavimentos.csv')
for k, v in dict(parede=par, caixilharia=cx, vidro=vd, cobertura=cob, pavimento=pav).items(): T[k] = T.id.map(v).fillna('sem registo')
for k, v in dict(r_parede=apar, r_janela=ajan, r_cobertura=acob, r_pavimento=apav).items(): T[k] = (T.id.map(v) / T.area).clip(upper=10)
eq.columns = ['id', 'funcao', 'equip', 'ano']; eq['id'] = pd.to_numeric(eq.id, errors='coerce'); eq = eq[eq.id.isin(T.id)]
ab = {'Águas Quentes Sanitárias': 'AQS', 'Aquecimento': 'AQ', 'Arrefecimento': 'AR'}
eq['k'] = np.where(eq.equip.str.contains('fotovoltaic'), 'PV', eq.funcao.map(ab).fillna('OUT') + ':' + eq.equip.str.strip())
tr = set(T.id[T.ano <= 2020]); x = eq[eq.id.isin(tr)].drop_duplicates(['id', 'k']).k.value_counts(); keep = [k for k in x.index[x >= 200] if not k.startswith('OUT')]
for k in keep: T['eq_' + k] = T.id.isin(eq.id[eq.k == k]).astype(int)
T['eq_nenhum registado'] = (~T.id.isin(eq.id)).astype(int)
T['alvo3'] = T.classe.map({'A+': 0, 'A': 0, 'B': 0, 'B-': 0, 'C': 0, 'D': 1, 'E': 2, 'F': 2}).astype(int)
T['perfil'] = T.groupby(['freguesia', 'periodo', 'tipo', 'pisos', 'zv', 'parede', 'caixilharia', 'vidro'], dropna=False).ngroup()
T.to_parquet(OUT + '/cascais_analitico.parquet', index=False); print(fluxo); print(T.shape, T.perfil.nunique())
