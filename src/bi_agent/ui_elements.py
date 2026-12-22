"""工作台共用的展示组件。交互控件由 Streamlit 渲染，所有业务文本均转义。"""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

from bi_agent.workspaces import WorkspaceSummary

# 所有小图标采用同一组 24px 线框，插画独立打包，离线可用。
ICONS = {
    "stack": '<ellipse cx="12" cy="5" rx="8.5" ry="3.4"/><path d="M3.5 5v14c0 4.5 17 4.5 17 0V5M3.5 12c0 4.6 17 4.6 17 0"/>',
    "bolt": '<path fill="currentColor" d="M9 2h9l-5 8h7L9 22l2-9H4z"/>',
    "clock": '<circle cx="12" cy="12" r="9.5"/><path d="M12 6v6l4 2"/>',
    "star": '<path fill="currentColor" d="m12 2 3 6 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1z"/>',
    "robot": '<rect x="4" y="7" width="16" height="13" rx="5"/><path d="M2 12v3m20-3v3M12 7V3M9 12v2m6-2v2m-5 3h4"/><circle cx="12" cy="3" r="1"/>',
    "tools": '<path d="M14 9A6 6 0 0 0 6 2l4 4-4 4-4-4a6 6 0 0 0 7 8l7 7a3 3 0 0 0 5-4Z" fill="currentColor"/><circle cx="18" cy="18" r="1.4" stroke="none" fill="white"/>',
    "puzzle": '<path fill="currentColor" d="M4 4h5a3 3 0 1 1 6 0h5v5a3 3 0 1 1 0 6v5h-5a3 3 0 1 0-6 0H4v-5a3 3 0 1 0 0-6Z"/>',
    "chart": '<path d="M3 3v18h18M7 15l4-5 4 2 6-7"/>',
}


def _image(data: bytes) -> str:
    return f'<img alt="" src="data:image/svg+xml;base64,{b64encode(data).decode()}" />'


@lru_cache
def icon(name: str, color: str = "") -> str:
    color = color or {"tools": "#15b683", "puzzle": "#328afe", "robot": "#7558ed"}.get(name, "#6353eb")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" stroke="{color}" stroke-width="1.9" '
           f'stroke-linecap="round" stroke-linejoin="round" fill="none">{ICONS[name]}</svg>')
    return _image(svg.replace("currentColor", color).encode())


@lru_cache
def _art(name: str) -> str:
    return _image((Path(__file__).with_name("ui_assets") / f"{name}.svg").read_bytes())


def brand() -> None:
    st.html(f"""
        <div class="brand">
          {_art("plane")}
          <div><strong>智能体分析平台</strong><small>多智能体数据分析</small></div>
        </div>""")


def mascot() -> None:
    st.html(f'<div class="mascot">{_art("assistant")}<strong>今天想分析什么？</strong></div>')


def welcome() -> None:
    st.html(f"""
        <section class="welcome">
          <div><h1>你好，欢迎使用智能体分析平台！</h1>
            <p>用自然语言提问，查看数据、图表与分析依据。</p></div>
          {_art("chip")}
        </section>""")


def title(text: str, symbol: str = "bolt", subtitle: str = "") -> None:
    note = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.html(f'<div class="panel-title"><h2>{icon(symbol)}{escape(text)}</h2>{note}</div>')


def features() -> None:
    items = (("robot", "Agent Loop", "执行循环"), ("tools", "Tool Use", "工具调用"),
             ("puzzle", "MCP", "外部服务"), ("star", "Skills", "领域技能"))
    cards = "".join(
        f'<div class="feature {symbol}"><span>{icon(symbol, "#ff9c24" if symbol == "star" else "")}</span>'
        f'<div><strong>{heading}</strong><small>{description}</small></div></div>'
        for symbol, heading, description in items
    )
    st.html(f'<div class="features">{cards}</div>')


def overview(workspace: WorkspaceSummary, enabled: bool) -> None:
    status = {"ok": "索引正常", "failed": "索引异常", "skipped": "未建索引"}.get(workspace.index_status, "索引未知")
    active = "good" if enabled else "muted"
    index = "good" if workspace.index_status == "ok" else "muted"
    st.html(f"""
        <div class="overview">
          <div class="panel-title"><h2>{icon("stack")}工作区概览</h2>
            <span class="index-state {index}">{status}</span></div>
          <div class="counters">
            <div><strong>{workspace.table_count:,}</strong><small>数据表</small></div>
            <div><strong>{workspace.row_total:,}</strong><small>数据行</small></div>
          </div>
          <div class="skill-status">{icon("star")}电商分析技能
            <span class="{active}">{"已启用" if enabled else "未启用"}</span></div>
        </div>""")


def key_numbers(metrics: dict) -> None:
    cells = "".join(
        f"<div><small>{escape(str(key))}</small><strong>{escape(str(value))}</strong></div>"
        for key, value in list(metrics.items())[:4]
    )
    if cells:
        st.html(f'<div class="key-numbers">{cells}</div>')
