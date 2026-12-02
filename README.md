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
│   ├── analises_relatorio.ipynb
│   └── separacao_dados.ipynb
├── relatorio/
│   └── figuras_relatorio/
├── README.md
└── requirements.txt
```

Ordem pra rodar: eda -> feat_eng -> modelos. O analises_relatorio gera as figuras de EDA do relatório.
Os CSVs originais devem ficar em dados/brutos.

FASE 1:

EDA e pré processamento de dados:

🧹 Pré-processamento e Tratamento de Dados

A etapa de higienização e engenharia de dados focou na preservação da variância original e na aplicação de regras de negócio, tratando a ausência de dados não apenas como falhas sistêmicas, mas como características de perfil essenciais para a modelagem de risco de crédito.

    Retificação de Intervalos Temporais: Registros de pontualidade e pagamentos antecipados, originalmente capturados no intervalo atípico (-100, 0], foram mapeados e retificados para o agrupamento lógico [0, 0] para evitar penalizações lineares incorretas e normalizar o peso da pontualidade.

    Tratamento de Consistência e Imputação (iFood & Google Maps):

        Separação de Tipos de Nulos: Implementação de lógica condicional para distinguir estabelecimentos que não operam ativamente nos aplicativos daqueles afetados por falhas de raspagem (Data Extraction Errors).

        Casos críticos de inconsistência (ex: restaurantes com contagem ativa de avaliações, mas com notas computadas como nulas ou falsos 0.0) foram relevados

        Tipagem Neutra para Ausentes: Preenchimento de vazios estruturais (ausência de cadastro na plataforma) com métricas absolutas (0 para contagens) e strings neutras de categorização, estruturando as features para futura vetorização (One-Hot Encoding).


