# -*- coding: utf-8 -*-
"""
app.py - Aplicação web (Streamlit)
----------------------------------
Classifica imagens de sinais de trânsito com o modelo treinado e guardado.

A aplicação permite:
  1) carregar uma ou várias imagens (ficheiro) ou tirar uma fotografia (câmara);
  2) ver a imagem submetida;
  3) classificar com o modelo guardado (modelo/modelo_final.keras);
  4) ver a classe prevista e as probabilidades de todas as classes;
  5) testar várias imagens seguidas (há um histórico da sessão).

Para correr no computador:   streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

PASTA_MODELO = Path(__file__).resolve().parent / "modelo"
LIMITE_CONFIANCA = 0.60         # abaixo disto mostramos um aviso

st.set_page_config(page_title="Classificador de Sinais de Trânsito", page_icon="🚦")


@st.cache_resource(show_spinner="A carregar o modelo...")
def carregar_modelo():
    """Carrega o modelo, a lista de classes e o pré-processamento guardado.
    O @st.cache_resource faz com que isto só aconteça uma vez."""
    import keras
    modelo = keras.models.load_model(PASTA_MODELO / "modelo_final.keras", compile=False)
    classes = json.loads((PASTA_MODELO / "classes.json").read_text(encoding="utf-8"))
    prep = json.loads((PASTA_MODELO / "preprocessamento.json").read_text(encoding="utf-8"))
    tamanho = tuple(prep["tamanho_entrada_app"])
    return modelo, classes, tamanho


def classificar(imagem, modelo, tamanho):
    """Recebe uma imagem (PIL) e devolve as probabilidades das 10 classes.
    O pré-processamento é igual ao do treino: converter para RGB e
    redimensionar para o tamanho guardado em preprocessamento.json.
    O resto (ampliar e normalizar) já está dentro do modelo."""
    imagem = imagem.convert("RGB").resize(tamanho, Image.BILINEAR)
    matriz = np.asarray(imagem, dtype="float32")        # formato (32, 32, 3)
    lote = np.expand_dims(matriz, axis=0)               # o modelo espera (1, 32, 32, 3)
    probabilidades = modelo.predict(lote, verbose=0)[0]
    return probabilidades


def recortar_sinal(nome, imagem, chave):
    """Permite ao utilizador recortar o sinal antes da classificação (útil quando
    a fotografia tem muito fundo, como fotos da internet ou da câmara)."""
    if not st.checkbox("✂️ Recortar sinal (para fotos com muito fundo)", key="chk_" + chave):
        return imagem

    largura, altura = imagem.size
    col_x, col_y = st.columns(2)
    with col_x:
        x_ini, x_fim = st.slider("Horizontal (%)", 0, 100, (15, 85), key="x_" + chave)
    with col_y:
        y_ini, y_fim = st.slider("Vertical (%)", 0, 100, (15, 85), key="y_" + chave)

    x1 = int(largura * x_ini / 100)
    x2 = max(x1 + 1, int(largura * x_fim / 100))
    y1 = int(altura * y_ini / 100)
    y2 = max(y1 + 1, int(altura * y_fim / 100))

    # Mostra a foto original com um retângulo vermelho na zona selecionada
    previa = imagem.convert("RGB").copy()
    espessura = max(2, min(largura, altura) // 150)
    ImageDraw.Draw(previa).rectangle([x1, y1, x2, y2], outline="red", width=espessura)
    st.image(previa, caption=nome + " (zona a classificar)", width=300)
    return imagem.crop((x1, y1, x2, y2))


def mostrar_resultado(nome, imagem, modelo, classes, tamanho, chave):
    """Mostra a imagem, a classe prevista e as probabilidades de cada classe."""
    imagem_final = recortar_sinal(nome, imagem, chave)
    probabilidades = classificar(imagem_final, modelo, tamanho)
    indice = int(np.argmax(probabilidades))     # classe com maior probabilidade
    confianca = float(probabilidades[indice])

    coluna_imagem, coluna_resultado = st.columns([1, 2])
    with coluna_imagem:
        st.image(imagem_final, caption=nome, width=200)      # imagem classificada
    with coluna_resultado:
        st.subheader(classes[indice])                        # classe prevista
        st.metric("Confiança", str(round(confianca * 100, 1)) + " %")
        if confianca < LIMITE_CONFIANCA:
            st.warning("Confiança baixa: tenta ativar 'Recortar sinal' ou confirmar se é uma das 10 classes.")
        tabela = pd.DataFrame({"classe": classes, "probabilidade": probabilidades})
        tabela = tabela.set_index("classe")
        st.bar_chart(tabela)                                 # gráfico de probabilidades
        with st.expander("Ver todas as probabilidades"):
            ordenada = tabela.sort_values("probabilidade", ascending=False)
            st.dataframe(ordenada.style.format("{:.2%}"))

    # Guardar no histórico da sessão (permite testar várias imagens seguidas).
    # O Streamlit volta a correr o script a cada clique, por isso usamos uma
    # "identificação" da imagem para não a registar mais do que uma vez.
    identificacao = nome + "_" + str(hash(imagem_final.tobytes()))
    if identificacao not in st.session_state.vistas:
        st.session_state.vistas.append(identificacao)
        st.session_state.historico.append({
            "imagem": nome,
            "previsão": classes[indice],
            "confiança": str(round(confianca * 100, 1)) + " %",
        })
    st.divider()


# ---------------------------------------------------------------------------
# Corpo da página
# ---------------------------------------------------------------------------
st.title("🚦 Classificador de Sinais de Trânsito")
st.caption("Transfer learning (MobileNetV2 + rede densa) | Inteligência Computacional 26/27 - Fase III")

modelo, classes, tamanho = carregar_modelo()

# O "session_state" guarda dados entre interações (aqui, o histórico)
if "historico" not in st.session_state:
    st.session_state.historico = []
if "vistas" not in st.session_state:
    st.session_state.vistas = []

separador_ficheiro, separador_camara = st.tabs(["📁 Carregar imagem(ns)", "📷 Câmara"])
imagens = []   # lista de (nome, imagem) a classificar

with separador_ficheiro:
    ficheiros = st.file_uploader("Escolhe uma ou várias imagens",
                                 type=["png", "jpg", "jpeg", "bmp"],
                                 accept_multiple_files=True)
    if ficheiros:
        for ficheiro in ficheiros:
            imagens.append((ficheiro.name, Image.open(ficheiro)))

with separador_camara:
    fotografia = st.camera_input("Tira uma fotografia ao sinal")
    if fotografia is not None:
        imagens.append(("câmara", Image.open(fotografia)))

st.info("Dica: se a foto tiver muito fundo (estrada/árvores), ativa a opção 'Recortar sinal' para enquadrar só o sinal.")

for i, (nome, imagem) in enumerate(imagens):
    mostrar_resultado(nome, imagem, modelo, classes, tamanho, str(i) + "_" + nome)

# Histórico das imagens já classificadas
if len(st.session_state.historico) > 0:
    st.subheader("Histórico desta sessão")
    st.dataframe(pd.DataFrame(st.session_state.historico))
    if st.button("Limpar histórico"):
        st.session_state.historico = []
        st.session_state.vistas = []
        st.rerun()
