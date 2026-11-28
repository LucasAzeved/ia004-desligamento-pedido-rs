# Desligamentos a pedido no RS: trabalho final IA004

Trabalho final da disciplina IA004 (Aprendizado de Máquina Supervisionado, UFRGS), de Lucas Azevedo e André Bergmann Lisboa.

**Pergunta:** dado um desligamento com carteira assinada no Rio Grande do Sul, ele foi a pedido do trabalhador? Classificação binária, a partir de características do trabalhador, do vínculo e do empregador.

## Dados

- **Fonte:** Ministério do Trabalho e Emprego, microdados não identificados do Novo CAGED, movimentações de setembro de 2025 (`CAGEDMOV202509`), no FTP do PDET (`ftp.mtps.gov.br`).
- **Recorte:** desligamentos no RS, sem morte, aposentadoria, culpa recíproca e tipo ignorado: 124.646 linhas.
- **Target:** `pediu_demissao` (1 = desligamento a pedido; 40,7%).
- **Arquivo:** [`data/caged_rs_202509_desligamentos.parquet`](data/caged_rs_202509_desligamentos.parquet) (1,3 MB). Colunas e faltantes em [`data/README.md`](data/README.md).

O notebook lê o Parquet direto deste repositório e sorteia uma amostra estratificada de 20.000 desligamentos (semente 42).

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `obter_dados.py` | documentação de como o Parquet foi gerado: baixa os microdados do FTP do MTE, confere o SHA-256, faz o recorte e troca os códigos pelos rótulos do dicionário oficial |
| `data/` | o Parquet e a descrição das colunas |
| `entrega_parcial.ipynb`, `entrega_final.ipynb` | os notebooks entregues (publicados ao fim de cada etapa) |

## Regerar os dados

```bash
pip install pandas py7zr openpyxl pyarrow
python obter_dados.py
```
