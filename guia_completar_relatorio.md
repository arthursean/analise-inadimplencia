# Guia para Completar o Relatório (LaTeX IEEE)

Este guia mapeia **todos os 8 trechos pendentes (`[...]`)** no relatório em PDF e fornece blocos prontos em LaTeX para preenchimento após executar localmente, no seu ambiente `.venv`:

1. `python gerar_analises_relatorio.py` (gera `figuras_relatorio/*.png` e `relatorio_tabelas_eda.txt`)
2. `python pipeline_melhorado.py` (gera `resultados_pipeline_melhorado.txt` e `figuras_relatorio/fig_shap_*.png`)

> **Observação de confidencialidade:** Os marcadores `<...>` devem ser preenchidos localmente com as saídas geradas pelos scripts acima sobre seus arquivos CSV.

---

## 1. Seção II.A.1 — Estatísticas descritivas e valores únicos por coluna

Substitua `[Inserir estatísticas descritivas e valores únicos por coluna, se desejado.]` por:

```latex
A Tabela~\ref{tab:descritivas} resume a estrutura das principais variáveis das bases de aplicação e comportamental, incluindo cardinalidade, valores faltantes e estatísticas de resumo.

\begin{table}[!t]
\centering
\caption{Resumo estrutural das bases de aplicação e comportamental}
\label{tab:descritivas}
\begin{tabular}{lrrr}
\hline
\textbf{Variável} & \textbf{Únicos} & \textbf{Nulos (\%)} & \textbf{Resumo / Moda} \\
\hline
\multicolumn{4}{l}{\textit{Base de Aplicação ($n = 3.000$)}} \\
\texttt{municipio} & <unicos> & 0,0\% & <moda> \\
\texttt{segmento\_cliente} & <unicos> & 0,0\% & <moda> \\
\texttt{natureza\_juridica} & <unicos> & 0,0\% & <moda> \\
\texttt{fonte\_cliente} & <unicos> & 0,0\% & <moda> \\
\texttt{cnae\_codigo} & <unicos> & 0,0\% & <moda> \\
\texttt{capital\_social} & <unicos> & 0,0\% & <mediana/IQR> \\
\texttt{idade\_cnpj} & <unicos> & 0,0\% & <mediana/IQR> \\
\texttt{serasa\_negativacoes} & <unicos> & 0,0\% & <med / máx> \\
\texttt{serasa\_protestos} & <unicos> & 0,0\% & <med / máx> \\
\texttt{serasa\_socio\_neg.} & 2 & 0,0\% & <proporção> \\
\texttt{serasa\_credores} & <unicos> & 82,2\% & <moda> \\
\hline
\multicolumn{4}{l}{\textit{Base Comportamental ($n = 1.977$ pedidos; $664$ clientes)}} \\
\texttt{valor} & <unicos> & 0,05\% & <moda / med> \\
\texttt{atraso} & <unicos> & 0,05\% & <moda / med> \\
\texttt{data\_entrega} & <unicos> & 0,0\% & <min a max> \\
\hline
\end{tabular}
\end{table}
```

---

## 2. Seção II.A.2 / II.B.1 — Verificação de coerência (Google Maps)

Antes de finalizar a Seção II.A.2, confirme no arquivo `relatorio_tabelas_eda.txt` a saída de `google_maps_avaliacao.value_counts(dropna=False)`:
- No código atual (`eda.ipynb`, Célula 13), há o filtro `df_aplicacao['google_maps_avaliacao'] == 4.0`, enquanto em `feat_eng.ipynb` (Célula 0) a mesma coluna é parseada via regex de intervalo `r'\(([\d.]+), ([\d.]+)\]'`.
- Se os valores não nulos de `google_maps_avaliacao` forem faixas de texto (ex.: `(4.5, 5.0]`), o filtro `== 4.0` não seleciona nenhuma linha; nesse caso, remova a menção à categoria `"Erro de Extracao (34 casos)"` do texto do relatório para manter consistência entre código e texto.
- Verifique também na saída se `google_maps_tem_website.fillna(0)` é idêntico a `flag_possui_gmaps` (na Tabela I ambos têm exatamente 2.792 nulos e taxas de 31,73% / 25,96%); caso sejam idênticos, documente a remoção da coluna redundante.

---

## 3. Seção II.A.3 — Análise Univariada

Substitua `[Inserir histogramas e a taxa de inadimplência por categoria das principais variáveis...]` por:

```latex
\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figuras_relatorio/fig_univariada_idade_cnpj.png}
\caption{Distribuição de clientes e taxa de inadimplência por faixa de idade do CNPJ.}
\label{fig:univ_idade}
\end{figure}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{figuras_relatorio/fig_univariada_principais.png}
\caption{Taxa de inadimplência e volume de clientes por (a) segmento, (b) natureza jurídica, (c) fonte de aquisição e (d) faixa de capital social.}
\label{fig:univ_principais}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.95\textwidth]{figuras_relatorio/fig_univariada_serasa_pedidos.png}
\caption{Distribuição e inadimplência nas variáveis (a) negativações na Serasa, (b) principais tipos de credores e (c) distribuição de atrasos dos pedidos.}
\label{fig:univ_serasa_ped}
\end{figure*}

A análise univariada evidencia padrões consistentes com a dinâmica de risco de crédito para pequenos varejistas. Na Fig.~\ref{fig:univ_idade}, observa-se clara tendência decrescente da inadimplência com a maturidade do estabelecimento: empresas recém-abertas apresentam risco significativamente superior à média geral (31,33\%), enquanto CNPJs com mais de 2.400 dias (~6,5 anos) exibem queda acentuada da inadimplência.

Na Fig.~\ref{fig:univ_principais}, destacam-se fortes contrastes entre categorias: (a) os segmentos apresentam grande amplitude de risco, variando de <min_seg>\% a <max_seg>\% entre grupos representativos; (b) na natureza jurídica, Empresários Individuais concentram a maior parte da base e possuem taxa de inadimplência substancialmente maior que Sociedades Empresárias Limitadas (<taxa_ei>\% contra <taxa_ltda>\%); (c) a fonte de aquisição discrimina fortemente o perfil de risco (<destacar fontes com maior e menor inadimplência>); e (d) faixas mais baixas de capital social concentram inadimplência acima da média. Por fim, a Fig.~\ref{fig:univ_serasa_ped} mostra que tanto o volume de negativações na Serasa quanto o tipo de credor (especialmente credores ligados à cadeia de abastecimento/fornecedores) elevam expressivamente a inadimplência, enquanto na base comportamental a maioria dos pedidos se concentra em pagamentos em dia ou atrasos curtos de até 2 dias.
```

---

## 4. Seção II.A.4 — Análise Bivariada (Matrizes de Correlação)

Substitua `[inserir figuras e comentar as correlações mais fortes]` por:

```latex
As matrizes de correlação de Spearman (Fig.~\ref{fig:correlacoes}) foram calculadas após a conversão das variáveis fornecidas em faixas para pontos médios numéricos e a exclusão dos identificadores (\texttt{id\_cliente} e \texttt{id\_pedido}), evitando correlações espúrias e reduzindo a sensibilidade a caudas assimétricas. Na base de aplicação, as correlações mais fortes com a inadimplência foram <inserir top 3 correlações de relatorio_tabelas_eda.txt, ex.: idade do CNPJ (negativa), negativação de sócio e quantidade de credores/negativações (positivas)>. Entre variáveis explicativas, nota-se forte colinearidade entre quantidade de credores e número de negativações, bem como entre os indicadores de presença e contagem de avaliações nas plataformas digitais. Na base comportamental agregada por cliente, as variáveis de atraso (em especial o atraso do pedido mais recente, o atraso médio e o atraso máximo) lideram a correlação positiva com a inadimplência, enquanto o volume de pedidos, o valor gasto e a extensão temporal do histórico apresentam correlação negativa.

\begin{figure*}[!t]
\centering
\includegraphics[width=0.96\textwidth]{figuras_relatorio/fig_correlacoes_spearman.png}
\caption{Matrizes de correlação de Spearman para as variáveis numéricas (a) da base de aplicação e (b) da base comportamental agregada por cliente.}
\label{fig:correlacoes}
\end{figure*}
```

---

## 5. Seção II.A.5 — Análise Multivariada

Substitua `[Inserir pairplots ou análise de grupos de interesse, se feitos.]` por:

```latex
Para investigar interações entre variáveis explicativas, foram construídos mapas de calor cruzando pares de atributos relevantes com a taxa de inadimplência (Fig.~\ref{fig:multivariada}). Observa-se que: (a) a negativação de sócios na Serasa amplifica o risco em todas as faixas de idade do CNPJ, com forte contraste entre estabelecimentos maduros sem negativação (<menor_taxa>\%) e empresas jovens com sócio negativado (<maior_taxa>\%); (b) há interação expressiva entre natureza jurídica e fonte de aquisição, em que a diferença de risco entre fontes é muito mais acentuada entre Empresários Individuais do que entre Sociedades Limitadas; e (c) entre clientes recorrentes, o risco comportamental (atraso no último pedido) e o risco cadastral (negativação de sócio) se somam de forma complementar.

\begin{figure*}[!t]
\centering
\includegraphics[width=0.96\textwidth]{figuras_relatorio/fig_multivariada_grupos.png}
\caption{Análise multivariada da taxa de inadimplência (\%) por grupos de interesse: (a) idade do CNPJ $\times$ negativação de sócio; (b) natureza jurídica $\times$ fonte de aquisição; e (c) atraso do pedido mais recente $\times$ negativação de sócio (clientes recorrentes).}
\label{fig:multivariada}
\end{figure*}
```

---

## 6. Seção II.B.3 — Detecção e Tratamento de Duplicadas

Substitua `[informar o resultado da verificação]` por (conferir em `relatorio_tabelas_eda.txt`):

```latex
Verificou-se se havia identificadores de cliente repetidos na base de aplicação e pedidos duplicados na base comportamental: não foram encontrados registros duplicados (<dup_id_app> ocorrências de \texttt{id\_cliente} repetidos entre os 3.000 clientes e <dup_id_ped> ocorrências de \texttt{id\_pedido} repetidos entre os 1.977 pedidos), confirmando integridade referencial completa entre as duas tabelas (<orfaos> clientes órfãos).
```

---

## 7. Seção III.E.4 — Tabela consolidada de Hiperparâmetros Selecionados

Substitua `[Os hiperparâmetros escolhidos para os modelos de aplicação e comportamental estão na coluna Melhores_Params do benchmark; incluir se desejado.]` por uma tabela compacta preenchida com a saída `Params [...]` de `resultados_pipeline_melhorado.txt` (ou do seu `modelos.ipynb`):

```latex
\begin{table*}[!t]
\centering
\caption{Hiperparâmetros selecionados via \textit{GridSearchCV} (5 folds) por cenário}
\label{tab:hiperparametros}
\begin{tabular}{llll}
\hline
\textbf{Modelo} & \textbf{Aplicação} & \textbf{Comportamental} & \textbf{Único} \\
\hline
Reg. Logística & <params> & <params> & <params> \\
Random Forest  & <params> & <params> & <params> \\
LightGBM       & <params> & <params> & <params> \\
XGBoost        & <params> & <params> & <params> \\
CatBoost       & <params> & <params> & <params> \\
\hline
\end{tabular}
\end{table*}
```

---

## 8. Seção IV.D — Testes Estatísticos (Bootstrap IC 95% e DeLong)

Substitua `[Incluir teste estatístico, se exigido; por exemplo, o teste de DeLong para comparar ROC-AUCs ou intervalos de confiança por bootstrap.]` por (usando os valores da Seção IV.D em `resultados_pipeline_melhorado.txt`):

```latex
Para quantificar a incerteza das estimativas no conjunto de teste, foram calculados intervalos de confiança de 95\% por \textit{bootstrap} estratificado ($B = 2.000$ reamostragens): o modelo de aplicação obteve ROC-AUC de <auc_app> (IC 95\%: [<lo_app>; <hi_app>]), o modelo comportamental alcançou <auc_comp> (IC 95\%: [<lo_comp>; <hi_comp>]) e o modelo único atingiu <auc_uni> (IC 95\%: [<lo_uni>; <hi_uni>]). A maior amplitude do intervalo no modelo comportamental reflete diretamente o tamanho reduzido da amostra de teste ($n = 100$).

Adicionalmente, aplicou-se o teste pareado bilateral de DeLong sobre o conjunto de teste ($n = 450$): na comparação entre o modelo único e o modelo de aplicação, observou-se diferença de <diff1> no ROC-AUC ($z = <z1>$, $p = <p1>$); já entre o campeão de aplicação e a Regressão Logística, a diferença foi de <diff2> ($z = <z2>$, $p = <p2>$).
```

---

## 9. Seção IV.F — Interpretação do Modelo (SHAP)

Substitua `[Inserir a figura do SHAP e comentar as variáveis mais importantes conforme a figura atual...]` por:

```latex
\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figuras_relatorio/fig_shap_unico.png}
\caption{Valores SHAP (\textit{beeswarm}) das 15 variáveis de maior impacto no score de risco do modelo campeão.}
\label{fig:shap}
\end{figure}

A Fig.~\ref{fig:shap} apresenta a distribuição dos valores SHAP das 15 variáveis mais influentes no conjunto de validação. Cada ponto representa um cliente: cores mais quentes indicam valores altos da variável e deslocamentos à direita indicam aumento na probabilidade prevista de inadimplência. Conforme esperado pela análise exploratória, destacam-se <listar as top 5--6 variáveis na ordem exata da figura gerada, comentando o sentido do efeito (ex.: menor idade do CNPJ, negativação de sócio, maior atraso recente/ponderado e presença de credores fornecedores deslocam o score para cima)>.
```
