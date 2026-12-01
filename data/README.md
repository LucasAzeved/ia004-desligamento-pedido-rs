# Dados do trabalho final

| Arquivo | Origem | Papel |
|---|---|---|
| `caged_rs_202509_desligamentos.parquet` (1,3 MB) | `obter_dados.py` (raiz do repositório) | entrada do notebook: os 124.646 desligamentos no RS em setembro de 2025 (população inteira do recorte), 19 preditores, `tipo_desligamento` (só descritivo) e o target `pediu_demissao`. A amostra de 20.000 é sorteada no notebook (seção 1, semente 42) |

O notebook lê o arquivo direto deste repositório:
`https://raw.githubusercontent.com/LucasAzeved/ia004-desligamento-pedido-rs/main/data/caged_rs_202509_desligamentos.parquet`

**Fonte:** Ministério do Trabalho e Emprego, microdados não identificados do Novo CAGED, no FTP do PDET (`ftp.mtps.gov.br`):

- `/pdet/microdados/NOVO CAGED/2025/202509/CAGEDMOV202509.7z` (movimentações de setembro de 2025, 54 MB);
- `/pdet/microdados/NOVO CAGED/Layout Não-identificado Novo Caged Movimentação.xlsx` (dicionário dos códigos).

**Regerar:** `pip install pandas py7zr openpyxl pyarrow` e `python obter_dados.py`. O script baixa os dois arquivos para `dados_brutos/` (fora do git), confere o SHA-256 e grava o Parquet.

**Colunas**

| Coluna | Tipo | Conteúdo |
|---|---|---|
| `idade`, `salario`, `horas_contratuais` | numérico | anos; R$ por mês; horas semanais |
| `escolaridade`, `tamanho_estab` | texto (ordinal) | grau de instrução; faixa de empregados do estabelecimento em janeiro |
| `sexo`, `raca_cor`, `deficiencia` | texto | características do trabalhador |
| `setor` | texto | seção da CNAE 2.0 |
| `ocupacao_grande_grupo`, `ocupacao_subgrupo` | texto | 1º dígito e 2 primeiros dígitos da CBO 2002 |
| `municipio` | texto | município do estabelecimento |
| `categoria`, `tipo_empregador`, `tipo_estab` | texto | tipo de contrato; empregador CNPJ ou CPF; estabelecimento CNPJ, CAEPF ou CNO |
| `trab_parcial`, `trab_intermitente`, `aprendiz` | texto | indicadores do vínculo |
| `unidade_salario` | texto | unidade em que o salário foi contratado |
| `tipo_desligamento` | texto | tipo de desligamento; é o próprio target, nunca preditor |
| `pediu_demissao` | inteiro | target: 1 = desligamento a pedido |

**Faltantes disfarçados** (de propósito, para a EDA tratar): `salario == 0`, `raca_cor == "Não informada"`, `trab_parcial == "Não Identificado"`, `unidade_salario == "Não Identificado"`.
