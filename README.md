# Detecção de Anomalias em Transações em Python

Desafio de Projeto da DIO (Santander: Dados com Python e IA): detectar fraude
em transações reais de cartão de crédito com Python e machine learning.

## O problema e por que o desbalanceamento muda a avaliação

O dataset tem **284.807 transações** e apenas **492 fraudes (0,1727%)**.
Com uma classe tão rara, a **acurácia engana**: um modelo que previsse
"não é fraude" para tudo acertaria mais de 99,8% das vezes e não detectaria
fraude alguma (recall zero).

Por isso a avaliação é feita na **classe de fraude**:

- **Recall** — fraudes reais que o modelo encontrou;
- **Precisão** — alertas de fraude que realmente eram fraude;
- **F1** — equilíbrio entre precisão e recall;
- **AUC-ROC** e **AUC precisão–recall** — qualidade da ordenação por risco,
  sendo a curva precisão–recall a mais informativa neste desbalanceamento.

## Dados

Dataset público carregado direto pelo link, sem baixar o arquivo para o
repositório (ele passa do limite de 100 MB do GitHub):

```python
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(URL)
```

Colunas: `Time` (momento), `Amount` (valor), `Class` (resposta: 1 = fraude,
0 = normal) e `V1` a `V28`, transformadas por PCA por privacidade. Não há
valores nulos.

## Preparação dos dados

1. `log_amount = np.log1p(Amount)` para reduzir o efeito de valores extremos;
   a coluna original `Amount` é removida para não duplicar a informação.
2. Separação treino/teste **70/30** com `stratify` (mantém a proporção de
   fraudes: 344 no treino e 148 no teste) e `random_state=42`.
3. `StandardScaler` ajustado **somente no treino** e aplicado aos dois
   conjuntos, evitando vazamento de dados do teste.

## Modelos comparados

- **Regressão Logística** (`max_iter=1000`) — baseline interpretável;
- **Random Forest** (`n_estimators=50`, `max_depth=10`,
  `class_weight="balanced"`);
- **XGBoost** (`n_estimators=100`, `max_depth=4`, `scale_pos_weight=100`);
- **Pipeline** (`StandardScaler` + regressão logística) com limiar de decisão
  ajustado de 0,5 para 0,3;
- **GridSearchCV** no XGBoost (`max_depth` 3/5, `n_estimators` 50/100,
  `cv=3`, `scoring="recall"`).

## Resultados no conjunto de teste (classe de fraude)

| Modelo | Precisão | Recall | F1 | AUC-ROC | AUC-PR |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 0,8598 | 0,6216 | 0,7216 | 0,9566 | 0,7095 |
| Random Forest | 0,7108 | 0,7973 | 0,7516 | 0,9680 | 0,7975 |
| XGBoost | 0,8915 | 0,7770 | 0,8303 | 0,9756 | 0,8345 |
| Pipeline logística (limiar 0,5) | 0,8598 | 0,6216 | 0,7216 | 0,9566 | 0,7095 |
| Pipeline logística (limiar 0,3) | 0,7951 | 0,6554 | 0,7185 | 0,9566 | 0,7095 |
| XGBoost GridSearchCV | 0,5586 | 0,8378 | 0,6703 | 0,9723 | 0,8071 |

Leitura dos resultados:

- O **XGBoost** tem o melhor equilíbrio geral: maior F1 (0,8303), maior
  precisão (0,8915) e maior AUC-PR (0,8345), capturando 77,7% das fraudes.
- O **Random Forest** captura mais fraudes que o XGBoost padrão
  (recall 0,7973), mas com mais alertas falsos (precisão 0,7108).
- O **GridSearchCV por recall** (melhor combinação: `max_depth=3`,
  `n_estimators=50`; recall médio de validação cruzada 0,8546) atinge o maior
  recall no teste (0,8378), ao custo da menor precisão (0,5586): é a opção
  para quando perder uma fraude custa muito mais do que revisar alertas.
- Baixar o limiar do Pipeline de 0,5 para 0,3 sobe o recall de 0,6216 para
  0,6554 e baixa a precisão de 0,8598 para 0,7951 — o trade-off clássico
  entre capturar fraude e gerar alerta para revisão.

A escolha final depende do custo de negócio: equilíbrio (XGBoost) ou captura
máxima de fraude aceitando mais revisão manual (GridSearchCV por recall).

## Explicabilidade

- **Importância das variáveis (XGBoost):** `V14` domina (0,5932), seguida de
  `V17` (0,0941), `V10` (0,0590), `V4` (0,0425) e `V12` (0,0273). Como
  `V1`–`V28` são componentes de PCA anonimizadas, a leitura é de importância
  relativa, não de significado de negócio.
- **SHAP:** o gráfico resumo mostra o efeito global de cada variável na
  previsão de fraude e o gráfico waterfall explica uma transação de fraude
  real do teste, variável a variável — importante porque o banco precisa
  justificar bloqueios.

## O que foi feito em relação à abordagem da especialista

- Mantidos: dataset pelo link, `log_amount` com `np.log1p`, `StandardScaler`,
  split 70/30 com `stratify` e `random_state=42`, os três modelos com os
  mesmos hiperparâmetros de referência, curvas ROC e precisão–recall,
  Pipeline com limiar 0,3, GridSearchCV por recall, importância e SHAP.
- Ajustes próprios:
  - `StandardScaler` ajustado só no treino (a especialista padroniza antes da
    separação; ajustar só no treino evita vazamento de dados);
  - remoção da coluna `Amount` após criar `log_amount`, para não duplicar a
    mesma informação;
  - função única de avaliação com matriz de confusão e relatório completo
    para todos os modelos, incluindo AUC-PR;
  - explicação individual com waterfall do SHAP para uma fraude real;
  - verificações automáticas no fim do notebook (sem nulos, proporção de
    fraude preservada no split, métricas em faixa válida).

## Como executar

Abra `deteccao-anomalias-transacoes.ipynb` no Google Colab (ou Jupyter) e
execute todas as células do início ao fim. Bibliotecas: `pandas`, `numpy`,
`scikit-learn`, `xgboost`, `shap` e `matplotlib`. O notebook já está salvo
com as saídas da execução (tabelas e curvas) como evidência.

## Estrutura do repositório

- `deteccao-anomalias-transacoes.ipynb` — notebook completo e executado;
- `README.md` — este arquivo.

O dataset **não** está no repositório: é carregado pelo link público.
