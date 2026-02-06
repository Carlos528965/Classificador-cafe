import streamlit as st
import cv2
import numpy as np
import pandas as pd

# Configuração da página
st.set_page_config(page_title="Coffee Scanner - Classificação 100g", layout="wide")

st.title("☕ Coffee Scanner Pro")
st.subheader("Classificação de Peneiras e Origem via Visão Computacional")

# Upload da foto
uroller = st.file_uploader("Arraste a foto da amostra (Fundo Preto)", type=['jpg', 'png', 'jpeg'])

def processar_amostra(image_bytes):
    # Converter bytes para imagem OpenCV
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Processamento de Imagem
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    stats = {"17/18": 0, "16": 0, "14/15": 0, "Moka": 0, "Catação": 0}
    medidas = []

    # Passo 1: Calcular escala relativa
    for c in contornos:
        if cv2.contourArea(c) > 100 and len(c) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(c)
            medidas.append(min(d1, d2))
    
    if not medidas: return None, None
    
    mediana = np.median(medidas)

    # Passo 2: Classificação
    for c in contornos:
        if cv2.contourArea(c) > 100 and len(c) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(c)
            largura, comprimento = min(d1, d2), max(d1, d2)
            proporcao = largura / comprimento
            
            if proporcao > 0.88: stats["Moka"] += 1
            elif largura > mediana * 1.10: stats["17/18"] += 1
            elif largura >= mediana * 0.95: stats["16"] += 1
            elif largura >= mediana * 0.75: stats["14/15"] += 1
            else: stats["Catação"] += 1
            
    return stats, img

if uroller is not None:
    resultados, img_original = processar_amostra(uroller.read())
    
    if resultados:
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(img_original, caption="Foto da Amostra", use_column_width=True)
            
        with col2:
            st.write("### Relatório de Classificação")
            df = pd.DataFrame(resultados.items(), columns=["Categoria", "Qtd Grãos"])
            st.table(df)
            
            # Lógica de Diagnóstico Pano vs Varreção
            total_graos = sum(resultados.values())
            perc_catacao = (resultados["Catação"] / total_graos) * 100
            
            st.write("---")
            if perc_catacao > 10:
                st.error(f"Diagnóstico: **CAFÉ DE VARREÇÃO**")
                st.write(f"Motivo: Alto índice de catação ({perc_catacao:.1f}%). Grãos irregulares detectados.")
            else:
                st.success(f"Diagnóstico: **CAFÉ DE PANO**")
                st.write(f"Motivo: Amostra limpa. Catação abaixo do limite tolerável ({perc_catacao:.1f}%).")
    else:
        st.warning("Não foi possível detectar grãos. Verifique a iluminação e o fundo preto.")
