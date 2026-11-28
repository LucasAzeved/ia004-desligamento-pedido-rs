"""Obtém a base do trabalho final da IA004 a partir dos microdados oficiais do Novo CAGED.

Documenta como foi gerado o Parquet que o notebook lê. O notebook não roda este script:
lê o arquivo já publicado em data/.

Pergunta: dado um desligamento com carteira assinada no RS, ele foi a pedido do trabalhador?
Unidade: o desligamento (uma linha do arquivo CAGEDMOV de setembro de 2025).

Fonte: Ministério do Trabalho e Emprego (MTE), microdados não identificados do Novo CAGED,
FTP do PDET (ftp.mtps.gov.br):
- /pdet/microdados/NOVO CAGED/2025/202509/CAGEDMOV202509.7z  (movimentações, 54 MB)
- /pdet/microdados/NOVO CAGED/Layout Não-identificado Novo Caged Movimentação.xlsx  (dicionário)

O que este script faz, e o que ele deixa para o notebook:
- Recorte da população e definição do target: decisões de escopo, sem nenhum ajuste a dados.
- Troca de códigos por rótulos legíveis, pelo dicionário oficial. É um mapeamento fixo, sem fit.
- Os "não identificado" e o salário zero ficam como estão. Descobri-los e tratá-los como
  faltantes é trabalho da EDA e do pré-processamento (faltante disfarçado).
- Outliers de salário também ficam: a decisão é da EDA.
- A amostra também fica para o notebook: o arquivo traz a população inteira do recorte,
  e o sorteio (semente fixa) aparece à vista de quem corrige.

Uso:    pip install pandas py7zr openpyxl pyarrow
        python obter_dados.py
Gera:   data/caged_rs_202509_desligamentos.parquet (os brutos ficam em dados_brutos/, fora do git)
"""

import hashlib
from ftplib import FTP
from pathlib import Path

import pandas as pd
import py7zr

PASTA = Path(__file__).parent
BRUTO = PASTA / "dados_brutos"
COMPETENCIA = "202509"
UF_RS = 43
SAIDA = PASTA / "data" / f"caged_rs_{COMPETENCIA}_desligamentos.parquet"

FTP_HOST = "ftp.mtps.gov.br"
# nome local: (pasta no FTP, nome no FTP, SHA-256 do arquivo usado no trabalho).
# O hash denuncia uma republicação do MTE com correções, que mudaria os números.
ARQUIVOS = {
    f"CAGEDMOV{COMPETENCIA}.7z": (
        f"/pdet/microdados/NOVO CAGED/2025/{COMPETENCIA}",
        f"CAGEDMOV{COMPETENCIA}.7z",
        "34ae7001305872a95214bb0598dab76bc87596fa13ed6520cd80b063671046c8",
    ),
    "layout_movimentacao.xlsx": (
        "/pdet/microdados/NOVO CAGED",
        "Layout Não-identificado Novo Caged Movimentação.xlsx",
        "0490f7ef84fd05db2d89cf22f56d8cf7262ceb14c9d7db1cca2bae422e6423ce",
    ),
}

PEDIDO = 40  # "Desligamento a pedido"
# Fora do escopo: não são decisão de nenhuma das partes (morte, aposentadoria), são raros
# demais para formar padrão (culpa recíproca) ou não têm o tipo informado, ou seja, não têm target.
FORA_DO_ESCOPO = {
    33: "culpa recíproca",
    50: "aposentadoria",
    60: "morte",
    98: "tipo ignorado",
}

GRANDE_GRUPO_CBO = {
    "0": "Forças armadas, policiais e bombeiros militares",
    "1": "Dirigentes e gerentes",
    "2": "Profissionais das ciências e das artes",
    "3": "Técnicos de nível médio",
    "4": "Trabalhadores de serviços administrativos",
    "5": "Trabalhadores dos serviços e vendedores",
    "6": "Trabalhadores agropecuários, florestais e da pesca",
    "7": "Trabalhadores da produção industrial (sistemas discretos)",
    "8": "Trabalhadores da produção industrial (sistemas contínuos)",
    "9": "Trabalhadores de manutenção e reparação",
}


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar() -> None:
    BRUTO.mkdir(exist_ok=True)
    for nome, (pasta, nome_ftp, hash_esperado) in ARQUIVOS.items():
        destino = BRUTO / nome
        if not (destino.exists() and sha256(destino) == hash_esperado):
            print(f"  baixando {nome_ftp}")
            # O servidor do MTE usa latin-1 nos nomes de arquivo (o layout tem acentos).
            with (
                FTP(FTP_HOST, encoding="latin-1", timeout=120) as ftp,
                open(destino, "wb") as f,
            ):
                ftp.login()
                ftp.cwd(pasta)
                ftp.retrbinary(f"RETR {nome_ftp}", f.write)
        if sha256(destino) != hash_esperado:
            raise RuntimeError(
                f"{nome} difere do arquivo usado no trabalho (republicação do MTE?)"
            )


def ler_microdados() -> pd.DataFrame:
    txt = BRUTO / f"CAGEDMOV{COMPETENCIA}.txt"
    if not txt.exists():
        with py7zr.SevenZipFile(BRUTO / f"CAGEDMOV{COMPETENCIA}.7z") as z:
            z.extractall(path=BRUTO)
    return pd.read_csv(txt, sep=";", encoding="utf-8", decimal=",", low_memory=False)


def ler_dicionario() -> dict[str, dict]:
    """Uma aba por variável no layout oficial: código -> descrição."""
    abas = pd.read_excel(BRUTO / "layout_movimentacao.xlsx", sheet_name=None)
    return {
        nome: dict(zip(aba.iloc[:, 0], aba.iloc[:, 1].astype(str).str.strip()))
        for nome, aba in abas.items()
        if nome != "Layout"
    }


def recortar(df: pd.DataFrame) -> pd.DataFrame:
    passos = [
        ("movimentações no RS", df["uf"] == UF_RS),
        ("só desligamentos", df["saldomovimentação"] == -1),
        ("tipo dentro do escopo", ~df["tipomovimentação"].isin(FORA_DO_ESCOPO)),
    ]
    mascara = pd.Series(True, index=df.index)
    for nome, cond in passos:
        antes = int(mascara.sum())
        mascara &= cond
        print(f"  {nome:24s} {antes:>10,} -> {int(mascara.sum()):>10,}")
    return df[mascara]


def decodificar(df: pd.DataFrame, dic: dict[str, dict]) -> pd.DataFrame:
    def rotulo(coluna: str) -> pd.Series:
        # Código ausente do dicionário vira "Não identificado" (não ocorre em 09/2025).
        return df[coluna].map(dic[coluna]).fillna("Não identificado")

    cbo = df["cbo2002ocupação"].astype(int).astype(str).str.zfill(6)
    # Aprendiz aparece de duas formas no arquivo: o indicador e a categoria 103.
    aprendiz = (df["indicadoraprendiz"] == 1) | (df["categoria"] == 103)
    return pd.DataFrame(
        {
            # numéricos
            "idade": df["idade"],
            "salario": df["salário"],
            "horas_contratuais": df["horascontratuais"],
            # ordinais (a ordem é definida no notebook)
            "escolaridade": rotulo("graudeinstrução"),
            "tamanho_estab": rotulo("tamestabjan"),
            # nominais
            "sexo": rotulo("sexo"),
            "raca_cor": rotulo("raçacor"),
            "deficiencia": rotulo("tipodedeficiência"),
            "setor": rotulo("seção"),
            # A CBO tem 6 dígitos e 1.400+ ocupações no RS. O 1º dígito (grande grupo) e os
            # 2 primeiros (subgrupo principal) são agregações da própria classificação oficial.
            "ocupacao_grande_grupo": cbo.str[0].map(GRANDE_GRUPO_CBO),
            # prefixo de texto para o código não ser lido como número (e não perder o zero à esquerda)
            "ocupacao_subgrupo": "CBO " + cbo.str[:2],
            "municipio": rotulo("município"),
            "categoria": rotulo("categoria"),
            "tipo_empregador": rotulo("tipoempregador"),
            "tipo_estab": rotulo("tipoestabelecimento"),
            "trab_parcial": rotulo("indtrabparcial"),
            "trab_intermitente": rotulo("indtrabintermitente"),
            "aprendiz": aprendiz.map({True: "Sim", False: "Não"}),
            "unidade_salario": rotulo("unidadesaláriocódigo"),
            # Só para descrever o target na EDA. NUNCA entra como preditor: é o próprio target.
            "tipo_desligamento": rotulo("tipomovimentação"),
            # target
            "pediu_demissao": (df["tipomovimentação"] == PEDIDO).astype(int),
        }
    ).reset_index(drop=True)


def main() -> None:
    print("Download:")
    baixar()
    bruto = ler_microdados()
    print("Recorte:")
    base = decodificar(recortar(bruto), ler_dicionario())
    SAIDA.parent.mkdir(exist_ok=True)
    # Parquet: preserva os tipos (texto continua texto) e comprime bem as categorias repetidas.
    base.to_parquet(SAIDA, index=False)

    print(f"\npopulação: {len(base):,} x {base.shape[1]} colunas")
    print(f"a pedido: {base['pediu_demissao'].mean():.3f}")
    print(f"gravado: {SAIDA.relative_to(PASTA)} ({SAIDA.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
