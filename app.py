"""通用多智能体工作台入口。"""

from pathlib import Path

import streamlit as st

from bi_agent.models import load_config
from bi_agent.universal_ui import render_universal_workspace


st.set_page_config(page_title="智能体分析平台", page_icon=":material/insights:", layout="wide")
st.html(Path(__file__).with_name("app.css"))
render_universal_workspace(load_config())
