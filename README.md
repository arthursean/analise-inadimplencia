# analise-inadimplencia

## Estrutura

```
analise-inadimplencia/
├── dados/
│   ├── brutos/        bases originais (não versionadas)
│   └── tratados/      dados_limpos_* gerados pelo eda
├── notebooks/
│   ├── eda.ipynb
│   ├── feat_eng.ipynb
│   ├── modelos.ipynb
│   └── analises_relatorio.ipynb
├── relatorio/
│   └── figuras_relatorio/
├── README.md
└── requirements.txt
```

Ordem pra rodar: eda -> feat_eng -> modelos. O analises_relatorio gera as figuras de EDA do relatório.
Os CSVs originais devem ficar em dados/brutos.


