# 🏭 Pipeline Preditivo Industrial: Previsão de Produtividade em Obras

**Criado por André Leardine**

Este repositório contém um pipeline completo de Machine Learning para **prever a produtividade diária em uma obra industrial de refrigeração**. O projeto simula um cenário realista onde dados históricos são usados para treinar um modelo capaz de antecipar se a produtividade de um dia ficará abaixo da meta, permitindo uma gestão de obra mais proativa e baseada em dados.

Este projeto demonstra um ciclo completo de Data Science, desde a geração de dados e análise exploratória até o treinamento, avaliação e interpretação de modelos preditivos.

---

## 🎯 O Problema de Negócio

Em qualquer obra, a produtividade diária (ex: soldas por hora-homem) é um KPI crucial. Variações inesperadas podem levar a atrasos e estouros de orçamento. O objetivo deste projeto é responder à seguinte pergunta:

> **"Com base nas condições de hoje (clima, equipe, fase da obra, etc.), podemos prever se a produtividade de amanhã ficará abaixo da meta?"**

Um modelo que responde a essa pergunta com boa acurácia é uma ferramenta poderosa para um gerente de projetos, permitindo tomar ações preventivas como:

-   Realocar mão de obra
-   Ajustar o cronograma
-   Intensificar a supervisão em dias de risco

---

## ⚙️ Arquitetura do Pipeline

O projeto é estruturado como um pipeline sequencial, onde a saída de uma etapa é a entrada da próxima:

1.  **Geração de Dados (`data/`)**: Um script Python gera um dataset sintético, porém realista, simulando 1 ano de dados de uma obra, com variáveis como fase, equipe, clima e disponibilidade de material.

2.  **Pipeline de Dados (`pipeline/data_pipeline.py`)**: Módulo responsável por carregar, limpar, transformar os dados e criar novas variáveis (Feature Engineering) para enriquecer o modelo.

3.  **Análise Exploratória (`pipeline/eda.py`)**: Antes de modelar, exploramos os dados para entender seus padrões e correlações através de visualizações.

4.  **Modelo Preditivo (`models/predictor.py`)**: O coração do projeto. Treina e avalia múltiplos modelos de Machine Learning (Regressão Logística, Random Forest, Gradient Boosting) e seleciona o melhor.

5.  **Visualizações (`visualizations/`)**: Pasta onde todos os gráficos gerados pela análise e avaliação são salvos.

6.  **Resultados (`outputs/`)**: Onde os resultados finais, como as métricas do modelo e a importância das variáveis, são salvos em formato JSON.

---

## 📊 Análise Exploratória de Dados (EDA) - Insights

A análise dos dados revelou insights cruciais sobre os fatores que impactam a produtividade na obra:

**1. Evolução da Produtividade ao Longo da Obra:** A produtividade varia drasticamente conforme a fase da obra, com picos durante as fases de tubulação.

![Evolução da Produtividade](visualizations/01_produtividade_timeline.png)

**2. Curva S de Avanço Físico:** A clássica "Curva S" da gestão de projetos, mostrando o avanço real contra o planejado.

![Curva S](visualizations/05_curva_s_avanco.png)

---

## 🤖 Resultados do Modelo Preditivo

Foram comparados 3 modelos de classificação. O modelo **Regressão Logística** apresentou o melhor equilíbrio entre as métricas, com um **F1-Score de 0.926** e uma **Acurácia de 89%** no conjunto de teste.

![Comparação de Modelos](visualizations/07_comparacao_modelos.png)

### Variáveis Mais Importantes

O resultado mais valioso para a gestão é a análise de importância das variáveis (Feature Importance). O modelo nos diz exatamente o que mais impacta a previsão, permitindo focar nos fatores corretos.

![Importância das Variáveis](visualizations/09_feature_importance.png)

**Principais Insights:**

1.  **Tamanho da Equipe e Chuva** são os fatores mais impactantes.
2.  A **fase da obra** (especialmente as de tubulação) é um forte preditor.
3.  A **disponibilidade de material** (`material_disponivel_pct`) tem um peso significativo, confirmando que problemas logísticos afetam diretamente a produtividade.

---

## ▶️ Como Executar

### Pré-requisitos

-   Python 3.9+

### 1. Clone o Repositório

```bash
git clone https://github.com/seu-usuario/pipeline-preditivo-industrial.git
cd pipeline-preditivo-industrial
```

### 2. Instale as Dependências

É recomendado criar um ambiente virtual:

```bash
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

Instale as bibliotecas necessárias:

```bash
pip install -r requirements.txt
```

### 3. Execute o Pipeline Completo

O script `main.py` executa todas as etapas de uma vez.

```bash
python main.py
```

Ao final da execução, as pastas `visualizations/` e `outputs/` estarão populadas com todos os resultados.

---

## 🛠️ Tecnologias Utilizadas

-   **Linguagem:** Python 3
-   **Bibliotecas Principais:**
    -   `pandas`: Manipulação e análise de dados.
    -   `numpy`: Computação numérica.
    -   `scikit-learn`: Treinamento e avaliação dos modelos de Machine Learning.
    -   `matplotlib` & `seaborn`: Visualização de dados.
