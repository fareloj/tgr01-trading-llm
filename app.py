import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
import time
import os
import sys

# Configuração da Página (Estilo Gemini/ChatGPT)
st.set_page_config(
    page_title="TGR-01 | IA Investment Platform",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo Customizado CSS
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #ffffff;
        border-radius: 10px;
    }
    .chat-bubble {
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        max-width: 80%;
    }
    .user-bubble {
        background-color: #2b2d31;
        align-self: flex-end;
        margin-left: auto;
    }
    .ai-bubble {
        background-color: #444654;
        align-self: flex-start;
    }
</style>
""", unsafe_allow_name_with_display=True)

# Sidebar - Seleção de Modelo e Modo
with st.sidebar:
    st.title("⚙️ TGR-01 Control")
    selected_model = st.selectbox(
        "Selecione o Modelo",
        ["FinGPT 8B (MBA)", "DeepSeek 8B (Equilibrado)", "Qwen 14B (Elite)", "DeepSeek 32B (Monstro)"],
        index=0
    )
    
    st.divider()
    
    mode = option_menu(
        menu_title="Navegação",
        options=["Chat Inteligente", "Trading Visual", "Treinamento"],
        icons=["chat-dots", "graph-up-arrow", "cpu"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "5!important", "background-color": "#262730"},
            "icon": {"color": "#00d4ff", "font-size": "20px"}, 
            "nav-link": {"font-size": "16px", "text-align": "left", "margin":"0px", "--hover-color": "#3e404b"},
            "nav-link-selected": {"background-color": "#00d4ff", "color": "black"},
        }
    )

# --- MODO: CHAT INTELIGENTE ---
if mode == "Chat Inteligente":
    st.header(f"💬 Chat com {selected_model}")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Exibe histórico de mensagens
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input do usuário
    if prompt := st.chat_input("Pergunte algo sobre o mercado financeiro..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            # Simulação de streaming (no futuro conectamos com o llm_loader)
            assistant_response = f"Analisando sua pergunta sobre '{prompt}' usando o {selected_model}..."
            for chunk in assistant_response.split():
                full_response += chunk + " "
                time.sleep(0.05)
                message_placeholder.markdown(full_response + "▌")
            message_placeholder.markdown(assistant_response)
        st.session_state.messages.append({"role": "assistant", "content": assistant_response})

# --- MODO: TRADING VISUAL ---
elif mode == "Trading Visual":
    st.header("📈 Simulação de Trading em Tempo Real")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Capital Atual", "R$ 100,30", "+R$ 0,30")
    with col2:
        st.metric("Meta", "R$ 800,00", "Faltam R$ 699,70")
    with col3:
        st.metric("Ativo Analisado", "PETR4", "R$ 29,48")

    # Gráfico de Evolução (Plotly)
    st.subheader("Evolução do Patrimônio")
    history_data = pd.DataFrame({
        'Rodada': list(range(1, 6)),
        'Patrimônio': [100.0, 98.24, 100.30, 100.30, 101.50]
    })
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_data['Rodada'], 
        y=history_data['Patrimônio'],
        mode='lines+markers',
        name='Patrimônio Total',
        line=dict(color='#00d4ff', width=3),
        marker=dict(size=10, color='#ffffff', line=dict(width=2, color='#00d4ff'))
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="Rodada da Simulação",
        yaxis_title="Valor (R$)"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Logs de Decisão da IA
    st.subheader("🧠 Log de Pensamento da IA")
    with st.expander("Ver raciocínio da última rodada (PETR4)", expanded=True):
        st.info("""
        **RACIOCÍNIO**: O preço da PETR4 rompeu o suporte de R$ 29,00. 
        Os fundamentos da empresa continuam fortes com a redução do endividamento.
        A meta de R$ 800 exige aproveitar janelas de oportunidade em ativos sólidos.
        
        **[ANÁLISE FINAL]**: COMPRAR (3 ações)
        """)

# --- MODO: TREINAMENTO ---
elif mode == "Treinamento":
    st.header("⚙️ Monitor de Fine-Tuning")
    st.write("Acompanhe o progresso do treinamento do 'Lobo da B3'.")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Simulação de progresso de treino
    for percent_complete in range(45, 101, 5):
        time.sleep(0.1)
        progress_bar.progress(percent_complete)
        status_text.text(f"Treinando Adaptadores LoRA... {percent_complete}% | Loss Atual: 1.24")
    
    st.success("Modelo pronto para validação!")
    st.code("Current Loss: 0.92 | Steps: 350/387 | GPU Temp: 68°C")
