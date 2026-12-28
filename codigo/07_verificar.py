"""07 - Confere os numeros do trabalho com os ficheiros de resultados. Nao treina nada e so usa Python base.
Uso: python 07_verificar.py <pasta PIJE_2026>"""
import csv, json, sys, os
B = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
L = lambda f: list(csv.DictReader(open(os.path.join(B, f), encoding='utf-8')))
R = lambda f: L('resultados/' + f)
def um(linhas, **k):
    x = [l for l in linhas if all(l[a] == b for a, b in k.items())]; assert len(x) == 1, (k, len(x)); return x[0]
T, DF, AB, MZ, G = R('teste_final.csv'), R('diferencas.csv'), R('abstencao.csv'), R('matriz.csv'), R('teste_por_grupo.csv')
RG, RS, F2, IS = R('revisao_regras_2021.csv'), R('revisao_respostas.csv'), R('revisao_duas_fases.csv'), R('revisao_isolamento.csv')
MT, OV, SE, AS, AM = R('matriz_transparente.csv'), R('outras_validacoes.csv'), R('sensibilidade.csv'), R('associacoes_ajustadas.csv'), R('aml_previsto_publicado.csv')
VT = json.load(open(os.path.join(B, 'resultados/versao_transparente.json'))); RES = json.load(open(os.path.join(B, 'resultados/resumo.json'))); FL = L('dados/fluxo_amostra.csv')
t = lambda m, k, c='valor': float(um(T, modelo=m, medida=k)[c]); ab = um(AB, nivel='C'); g23 = um(G, grupo='2023')
mz = lambda d, f, c: float(um(MZ, nivel='C', decisao=d, fragilidades=f)[c])
df = lambda c, k, x='diferenca': float(um(DF, comparacao=c, medida=k)[x])
rg = lambda a, y, c: float([l for l in RG if l['desenho'].startswith(a) and l['teste'] == y][0][c])
rs = lambda m, q, c='EF_em_100_visitas': float(um(RS, modo=m, fracao=q, modelo='aplicação')[c])
ph = lambda m, q, c='EF_em_100_visitas': float([l for l in F2 if l['modelo'] == m and abs(float(l['questionarios']) - q) < 1e-9][0][c])
iso = lambda p, c: float([l for l in IS if l['isolamento_parede'].startswith(p)][0][c])
ov = lambda v, c: float(um(OV, validacao=v, nivel='C')[c])
C = [  # seccao, afirmacao, valor escrito, casas decimais, valor calculado, ficheiro
 ('5.1', 'Habitações na amostra', 33016, 0, int(FL[-1]['n']), 'dados/fluxo_amostra.csv'),
 ('5.4', 'Certificados de treino', 21547, 0, RES['n_treino'], 'resumo.json'), ('5.4', 'Certificados para limiares', 3093, 0, RES['n_calibracao'], 'resumo.json'), ('5.4', 'Certificados de teste', 8376, 0, RES['n_teste'], 'resumo.json'),
 ('5.2', 'Abaixo de C no teste (%)', 51.6, 1, 100 * RES['pct_abaixoC_teste'], 'resumo.json'), ('5.2', 'E ou F no teste (%)', 19.7, 1, 100 * RES['pct_EF_teste'], 'resumo.json'),
 ('6.1', 'AUC abaixo de C, referência', .860, 3, t('C', 'auc_abaixoC'), 'teste_final.csv'), ('6.1', '  limite inferior', .837, 3, t('C', 'auc_abaixoC', 'ic_inf'), 'teste_final.csv'), ('6.1', '  limite superior', .880, 3, t('C', 'auc_abaixoC', 'ic_sup'), 'teste_final.csv'),
 ('6.1', 'Exatidão (%)', 78.3, 1, 100 * t('C', 'exatidao'), 'teste_final.csv'), ('6.1', 'AUC, mais antigas primeiro', .715, 3, t('antigo', 'auc_abaixoC'), 'teste_final.csv'),
 ('6.2', 'E-F em 100 visitas, mais antigas', 35, 0, 100 * t('antigo', 'EF_precisao_10'), 'teste_final.csv'), ('6.2', 'E-F em 100 visitas, fragilidades', 38, 0, 100 * t('fragilidades', 'EF_precisao_10'), 'teste_final.csv'),
 ('6.2', 'E-F em 100 visitas, A Registo', 44, 0, 100 * t('A', 'EF_precisao_10'), 'teste_final.csv'), ('6.2', 'E-F em 100 visitas, B Envolvente', 52, 0, 100 * t('B', 'EF_precisao_10'), 'teste_final.csv'), ('6.2', 'E-F em 100 visitas, C Sistemas', 58, 0, 100 * t('C', 'EF_precisao_10'), 'teste_final.csv'), ('6.2', 'E-F em 100 visitas, D Medições', 63, 0, 100 * t('D', 'EF_precisao_10'), 'teste_final.csv'), ('6.2', 'E-F em 100 visitas, aplicação', 54, 0, 100 * t('C_logistica', 'EF_precisao_10'), 'teste_final.csv'),
 ('6.2', 'Ganho face à idade (p.p.)', 11.6, 1, 100 * df('C - antigo', 'EF_captadas_10'), 'diferencas.csv'), ('6.2', '  limite inferior', 9.3, 1, 100 * df('C - antigo', 'EF_captadas_10', 'ic_inf'), 'diferencas.csv'), ('6.2', '  limite superior', 14.1, 1, 100 * df('C - antigo', 'EF_captadas_10', 'ic_sup'), 'diferencas.csv'),
 ('6.2', 'Questionário a 30%, referência', 59, 0, ph('referência', .3), 'revisao_duas_fases.csv'), ('6.2', '  limite inferior', 53, 0, ph('referência', .3, 'ic_inf'), 'revisao_duas_fases.csv'), ('6.2', '  limite superior', 62, 0, ph('referência', .3, 'ic_sup'), 'revisao_duas_fases.csv'), ('6.2', 'Questionário a 30%, aplicação', 52, 0, ph('aplicação', .3), 'revisao_duas_fases.csv'),
 ('6.3', '"Agir": abaixo de C (%)', 84, 0, 100 * mz('agir', 'todas', 'abaixoC'), 'matriz.csv'), ('6.3', '"Agir": E ou F (%)', 40, 0, 100 * mz('agir', 'todas', 'EF'), 'matriz.csv'), ('6.3', '"Auditar": abaixo de C (%)', 61, 0, 100 * mz('auditar', 'todas', 'abaixoC'), 'matriz.csv'), ('6.3', '"Não prioritária": abaixo de C (%)', 11, 0, 100 * mz('não prioritária', 'todas', 'abaixoC'), 'matriz.csv'), ('6.3', '"Não prioritária": E ou F (%)', 1.3, 1, 100 * mz('não prioritária', 'todas', 'EF'), 'matriz.csv'), ('6.3', '"Agir" sem fragilidades: casas', 264, 0, mz('agir', '0', 'n'), 'matriz.csv'), ('6.3', '"Agir" sem fragilidades: abaixo de C (%)', 82, 0, 100 * mz('agir', '0', 'abaixoC'), 'matriz.csv'),
 ('6.3', 'Isolamento desconhecido (% das casas)', 75.8, 1, 100 * iso('3', 'pct'), 'revisao_isolamento.csv'), ('6.3', 'AUC só com isolamento desconhecido', .774, 3, iso('3', 'auc_abaixoC'), 'revisao_isolamento.csv'), ('6.3', 'Isolamento existe: abaixo de C (%)', 4.8, 1, 100 * iso('1', 'abaixoC'), 'revisao_isolamento.csv'), ('6.3', 'Isolamento não existe: abaixo de C (%)', 40.1, 1, 100 * iso('2', 'abaixoC'), 'revisao_isolamento.csv'),
 ('6.4', 'Resposta certa em aberto, abaixo de C (%)', 92.6, 1, 100 * float(ab['cobertura_abaixoC']), 'abstencao.csv'), ('6.4', 'Resposta certa em aberto, C ou melhor (%)', 88.9, 1, 100 * float(ab['cobertura_C_ou_melhor']), 'abstencao.csv'), ('6.4', '  só em 2023 (%)', 85.8, 1, 100 * float(g23['cobertura_C_ou_melhor']), 'teste_por_grupo.csv'), ('6.4', '  2023 com limiares refeitos em 2022 (%)', 78.6, 1, 100 * rg('treino 2015-2020, limiares revistos', '2023', 'cobertura_C_ou_melhor'), 'revisao_regras_2021.csv'), ('6.4', '  "auditar" nesse caso (%)', 21.8, 1, 100 * rg('treino 2015-2020, limiares revistos', '2023', 'auditar'), 'revisao_regras_2021.csv'),
 ('6.5', 'AUC, divisão aleatória', .813, 3, ov('aleatória', 'auc_abaixoC'), 'outras_validacoes.csv'), ('6.5', 'AUC, perfis nunca vistos', .812, 3, ov('perfis separados', 'auc_abaixoC'), 'outras_validacoes.csv'), ('6.5', 'AUC, freguesia de fora', .807, 3, ov('freguesia de fora', 'auc_abaixoC'), 'outras_validacoes.csv'), ('6.5', 'AUC com regras de 2021 separadas', .861, 3, rg('treino até junho', '2022-2023', 'auc_abaixoC'), 'revisao_regras_2021.csv'), ('6.5', 'E-F em 100 visitas, regras separadas', 58, 0, rg('treino até junho', '2022-2023', 'EF_em_100_visitas'), 'revisao_regras_2021.csv'), ('6.5', 'C ou melhor em 2023, regras separadas (%)', 83.6, 1, 100 * rg('treino até junho', '2023', 'cobertura_C_ou_melhor'), 'revisao_regras_2021.csv'),
 ('6.4', '"Agir" que eram C ou melhor (%)', 16, 0, 100 - 100 * float(ab['abaixoC_em_agir']), 'abstencao.csv'), ('6.4', '"Auditar" com medições, nível D (%)', 29.5, 1, 100 * float(um(AB, nivel='D')['auditar']), 'abstencao.csv'), ('6.5', 'AUC em 2023, treino só com regras novas', .833, 3, rg('só regras novas', '2023', 'auc_abaixoC'), 'revisao_regras_2021.csv'), ('6.5', 'E-F em 100 visitas nesse caso', 47, 0, rg('só regras novas', '2023', 'EF_em_100_visitas'), 'revisao_regras_2021.csv'), ('6.5', 'E-F em 100 visitas em 2023, original', 57, 0, rg('original', '2023', 'EF_em_100_visitas'), 'revisao_regras_2021.csv'), ('6.8', 'E-F em 100 visitas, só registo, aplicação', 39, 0, 100 * t('A_logistica', 'EF_precisao_10'), 'teste_final.csv'), ('6.8', '30% de respostas erradas, aplicação', 41, 0, rs('resposta errada', '0.3'), 'revisao_respostas.csv'),
 ('6.8', '10% de respostas erradas, aplicação', 48, 0, rs('resposta errada', '0.1'), 'revisao_respostas.csv'), ('6.8', '20% de respostas erradas, aplicação', 44, 0, rs('resposta errada', '0.2'), 'revisao_respostas.csv'), ('6.8', '20% de "não sei", aplicação', 50, 0, rs('não sei', '0.2'), 'revisao_respostas.csv'),
 ('6.9', 'AUC abaixo de C, aplicação', .860, 3, VT['auc_abaixoC'], 'versao_transparente.json'), ('6.9', 'AUC E ou F, aplicação', .804, 3, VT['auc_EF'], 'versao_transparente.json'), ('6.9', '"Auditar", referência (%)', 32.4, 1, 100 * float(ab['auditar']), 'abstencao.csv'), ('6.9', '"Auditar", aplicação (%)', 40.7, 1, 100 * VT['auditar'], 'versao_transparente.json'),
]
co2 = [l for l in SE if 'CO2' in ' '.join(l.values()) or 'emiss' in ' '.join(l.values()).lower()]
if len(co2) == 1: C.append(('6.6', 'AUC se entrasse o CO2', .961, 3, float(co2[0]['auc_abaixoC']), 'sensibilidade.csv'))
mau = 0
print(f"{'Secção':7}{'Afirmação':46}{'No texto':>10}{'Calculado':>12}  Ficheiro")
for s, a, w, d, v, f in C:
    ok = abs(v - w) <= 0.5 * 10 ** -d + 1e-9; mau += not ok
    print(f"{s:7}{a:46}{w:>10}{v:>12.4f}  {f}{'' if ok else '   <-- NÃO CONFERE'}")
print(f"\n{len(C)} números verificados, {mau} não conferem.")
sys.exit(mau > 0)
