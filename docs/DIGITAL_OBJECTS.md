# Objetos digitais ao longo do ciclo de vida

Este índice liga as etapas da pesquisa aos objetos que permitem examiná-las e reproduzi-las. O planejamento e a comunicação do seminário conservam seu contexto histórico; o notebook aprovado e os protocolos dos produtos publicados são a referência para os resultados finais.

| Objeto | Identificador e estado | Conteúdo |
|---|---|---|
| D1 — Dataset observacional | [10.5281/zenodo.24549469](https://doi.org/10.5281/zenodo.24549469), publicado | Base região × hora, meteorologia estação × hora, dimensões, dicionários e qualidade |
| D2 — Dataset experimental | [10.5281/zenodo.24549473](https://doi.org/10.5281/zenodo.24549473), publicado | Atributos, protocolos, modelos, previsões, SHAP, permutação, seleção e avaliação |
| S — Software e notebook | [10.5281/zenodo.24549475](https://doi.org/10.5281/zenodo.24549475), publicado | Código da release v1.0.0 e pacote autossuficiente do notebook aprovado |
| D4 — Dossiê suplementar | [10.5281/zenodo.24789116](https://doi.org/10.5281/zenodo.24789116), publicado em 03/12/2026 | Planejamento, proveniência, auditorias, ONS intermediário integral, EDA histórica e apresentação derivada com 26 slides/páginas |

Os caminhos abaixo são relativos à raiz interna de cada pacote: `observational/` em D1, `experiments/` em D2, `PCS5787_Projeto/` no notebook de S e `dossie_suplementar/` em D4. Os links de código apontam para este repositório; a versão científica arquivada está na [tag v1.0.0](https://github.com/mtierro/pcs5787-wind-curtailment-bahia/tree/v1.0.0).

| Etapa | Onde examinar e como usar |
|---|---|
| 1. Planejamento e gestão | D4: `01_planejamento/` (proposta pública, DMPTool e Canvas). Ler `EVOLUCAO_METODOLOGICA.md` para distinguir hipóteses e planos iniciais do protocolo executado. |
| 2. Aquisição e proveniência | D4: `02_proveniencia_qualidade/manifest_*.csv` e `PROVENIENCIA_OBJETOS.csv`. D1: `provenance/`. Conferir fontes, snapshots e hashes. [`obtain_data`](../src/pcs5787/obtain_data.py) baixa produtos preparados do Zenodo; não adquire os brutos nacionais. |
| 3. Qualidade e preparação | D4: auditorias de frota, conservação ONS/Detail e `03_integracao/dicionario_ons.csv`. D1: `quality/` e `dictionaries/`. Conferir chaves, nulos, cobertura e exclusões; ausência não equivale a zero. |
| 4. Integração geográfica e temporal | D4: `03_integracao/ons.parquet` (3.642.912 × 12) e `reconstruir_ons_regional.py`. D1: `wind_sets_monthly.csv`, `plant_membership_monthly.csv`, `region_station_links.csv` e `regional_hourly.parquet`. A ponte confere 332.928 chaves e 26 campos, sem treinamento; não reconstrói a aquisição nacional. |
| 5. Análise exploratória | D4: `04_eda/Relatorio_EDA_Atributos.pdf`. S: notebook aprovado, seções 5 e 8–10. Identificar a população e a data de cada análise antes de comparar figuras históricas. |
| 6. Engenharia de atributos | D2: `features_h2.parquet`, `dictionaries/feature_definitions.csv` e `protocols/representation.json`. [`rebuild_h2_features`](../src/pcs5787/rebuild_h2_features.py) recompõe 51 variáveis com observações e pesos de D1. |
| 7. Modelagem e validação | D2: `models/model_registry.json`, `evaluation/split_dates.csv`, `evaluation/split_membership.parquet` e `predictions/hypotheses.parquet`. Consultar [protocolos](PROTOCOLS.md); recalcular métricas com `release_tools metrics` e conferir inferência dos 24 modelos pela suíte pública. |
| 8. SHAP, permutação e seleção | D2: `importance/`, `selection/`, `frozen/` e `evaluation/`; S: aprofundamento H2 do notebook. Conferir alinhamento das contribuições, rankings, datas e lista congelada; a política adaptativa não é validação direta da lista fixa. |
| 9. Reprodutibilidade | D1/D2: manifestos internos. S: [ambiente](../requirements/reproduction.txt), [testes](../tests/test_release.py) e [níveis de reprodução](REPRODUCTION.md). D4: `GUIA_REPRODUCAO.md` e `MANIFEST.sha256`. Distinguir validação sem treino, Run All e reajuste explícito. |
| 10. Comunicação e publicação | D4: `05_preservacao_comunicacao/PCS5787_seminario_26_slides.pptx` e `.pdf`, `INDICE_OBJETOS.csv` e `MATRIZ_RASTREABILIDADE.csv`. Os 27 slides ocultos do original não são distribuídos; o seminário precede o aprofundamento SHAP/seleção. [Publicação dos objetos digitais](PUBLICATION.md) registra os quatro DOIs públicos e seus hashes. |

## Leitura dos documentos históricos

Os README/REPORT de campanhas dentro do ZIP do notebook conservam 61 remissões relativas à árvore original. O dossiê oferece `05_preservacao_comunicacao/mapa_links_historicos.csv`: 50 remetem a arquivos públicos com os mesmos bytes, quatro a derivados públicos e sete a objetos apenas do acervo ou dependências históricas. Procurar `documento_no_zip` e `link_historico`; seguir `arquivo_publico` e `doi` respeitando a classificação. Um derivado não prova identidade de bytes nem execução completa de uma campanha.

O código em `experiments/` conserva suas dependências históricas. [PREPARATION.md](PREPARATION.md) e [REPRODUCTION.md](REPRODUCTION.md) delimitam o que é portátil. Documentos históricos com caminhos do acervo permanecem nos depósitos arquivados; sua presença não exige esses caminhos para a validação pública.

D4 complementa os três produtos existentes sem republicar seus datasets, modelos ou notebook. Cada componente mantém os créditos e condições de reutilização indicados em `FONTES_DIREITOS.md`. Foi publicado diretamente em 03/12/2026 e depois submetido à comunidade [bigdatagroup](https://zenodo.org/communities/bigdatagroup/). Os quatro pedidos permanecem em `submitted` na conferência dessa data; o acesso público independe da aceitação pela curadoria.
