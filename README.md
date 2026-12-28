# Matriz de Renovação: Cascais

Código, resultados e dados derivados do trabalho apresentado ao **Prémio Inovação Jovem Engenheiro 2026** da Ordem dos Engenheiros – Região Sul.

O trabalho estima que habitações existentes de Cascais estão abaixo da classe energética C. Usa só informação que existe antes de uma visita técnica: registo, observação da casa e sistemas. O objetivo é ajudar a decidir onde fazer as visitas.

Cada casa recebe uma de três decisões:

- **agir**: é muito provável que esteja abaixo de C;
- **auditar**: o modelo não tem certeza suficiente, por isso é preciso uma visita;
- **não prioritária**: é provável que seja C ou melhor.

Os limiares vêm de predição conforme condicional à classe, com uma margem de erro de 10% em cada grupo.

**Aplicação:** [https://cascais-pije-teste.lovable.app](https://matriz-cascais-pije-ror.lovable.app)

## Conferir em menos de um minuto

```bash
python codigo/07_verificar.py .
```

Este programa compara 62 números do texto com os ficheiros em `resultados/`. Não treina modelos e só precisa do Python base.

## Repetir os cálculos

Requisitos: Python 3.10, scikit-learn 1.7.2, pandas, numpy, scipy, openpyxl, pyarrow e joblib.

```bash
pip install scikit-learn==1.7.2 pandas numpy scipy openpyxl pyarrow joblib
```

`ORIGINAIS` é a pasta com os dois ficheiros de dados de origem (ver abaixo).

```bash
cd codigo
python 01_dados.py ORIGINAIS ../dados
python 02_modelos.py ../dados ../resultados
python 03_matriz_robustez.py ORIGINAIS ../dados ../resultados
python 04_exportar.py ../dados ../resultados ../app/data
python 05_versao_transparente.py ../dados ../resultados ../app/data
python 06_revisao.py ORIGINAIS ../dados ../resultados
```

A semente é 42. Num portátil, tudo demora entre cinco e dez minutos.

## Estrutura

| Pasta / ficheiro | Conteúdo |
|---|---|
| `codigo/` | Programas 01 a 07, a correr por ordem |
| `dados/` | Tabela analítica, previsões do teste e modelos treinados |
| `resultados/` | Tabelas CSV e JSON citadas no texto |
| `app/data/` | Modelos e tabelas exportados para a aplicação |
| `figuras/` | Figuras do trabalho |
| `versao_1/` | Primeira versão, guardada para comparação |
| `protocolo.md` | Plano escrito antes de treinar os modelos, com a lista do que foi acrescentado depois |
| `GUIA_DE_AUDITORIA.md` | Onde está a prova de cada afirmação e onde um auditor deve começar |
| `dicionario_dados.md` | Ficheiros de origem, problemas encontrados e construção das variáveis |
| `auditoria.md` | Auditoria ao artigo de partida |
| `registo_evidencia.csv` | Registo das evidências |

## Dados de origem

Os ficheiros originais não estão neste repositório.

| Ficheiro | Origem | SHA-256 |
|---|---|---|
| `CASCAIS_GENERAL_2014_2023_Building_Energy_Certificates.xlsx` | LNEG, Zenodo [10.5281/zenodo.25011844](https://doi.org/10.5281/zenodo.25011844) | `6ba248a1429b646e06049dca1b424f01df09ddc01f69fd86e44fd653b5a3f250` |
| `caracteristicas_edificios_portugal.zip` | ADENE / SCE, caracterização do edificado | `25d38fc27ffe58f8ce61812869f52ec027ef61880e16277bad84ff54a080827d` |

## Desenho do estudo

- **População:** 33 016 habitações existentes de Cascais com certificado energético.
- **Divisão temporal:** treino com 2015 a 2020, calibração com 2021 e teste com 2022 e 2023. O teste foi usado uma única vez.
- **Modelos:**
  - modelo de referência: gradient boosting por histogramas;
  - modelo da aplicação: regressão logística multinomial, mais fácil de verificar.
- **O modelo nunca usa** a classe, as emissões de CO2, o consumo simulado nem o ano de emissão.

## Limitações principais

- Só entram casas com certificado, e de um único concelho.
- No teste, as características das casas foram registadas por peritos. O desempenho com respostas de moradores ainda não foi medido.
- Nas casas C ou melhor, o erro foi de 11% em vez de 10%. Em 2023 foi de 14%.
