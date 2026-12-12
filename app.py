import os
import shutil
import subprocess
import uuid
import struct
import base64
import hashlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import trimesh
import streamlit.components.v1 as components


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ARCHA | 3D Heritage Reconstruction Studio",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).parent
DATA_DIR = BASE / "project_data"
OUTPUT_DIR = BASE / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

COLMAP_ROOT = Path(
    r"C:\Users\Shiva\OneDrive\Desktop\colmap-x64-windows-nocuda"
)
OPENMVS_BIN = Path(r"C:\openMVS")

COLMAP_BIN = COLMAP_ROOT / "bin"
COLMAP_EXE = COLMAP_BIN / "colmap.exe"
QT_PLUGINS = COLMAP_ROOT / "plugins"
QT_PLATFORMS = QT_PLUGINS / "platforms"

colmap = shutil.which("colmap")
if not colmap and COLMAP_EXE.exists():
    colmap = str(COLMAP_EXE)

# Colour for mesh faces that no photograph can see (stone tone instead of
# OpenMVS's default orange).  0x9A8D70 = 10128752
EMPTY_FACE_COLOR = "10128752"


# =========================================================
# 2. ARCHA PREMIUM PRODUCT DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{
 --bg:#090909;--panel:#151412;--panel2:#201d18;--ink:#f2eee6;--muted:#c0b9ac;
 --line:rgba(201,169,112,.24);--accent:#c49a5a;--accent2:#e0c18a;--soft:#8f887c;
}
html{scroll-behavior:smooth}
.stApp{background:radial-gradient(ellipse at 50% -15%,rgba(116,83,43,.18),transparent 42%),#090909;color:var(--ink);font-family:'DM Sans',sans-serif}
header[data-testid="stHeader"]{background:rgba(9,9,9,.88);backdrop-filter:blur(14px)}
.block-container{max-width:none;width:100%;padding:1.35rem clamp(1.25rem,3.2vw,3.6rem) 3.4rem}
[data-testid="stAppViewContainer"]>.main{width:100%}
[data-testid="stMainBlockContainer"]{max-width:none!important;width:100%!important}
/* One consistent type scale across the complete app */
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{font-family:'Manrope',sans-serif!important;color:var(--ink)!important;font-weight:700!important;letter-spacing:-.45px!important}
h1{font-size:clamp(2.35rem,3.2vw,3rem)!important;line-height:1.16!important}
h2{font-size:clamp(1.9rem,2.5vw,2.25rem)!important;line-height:1.22!important}
h3{font-size:1.5rem!important;line-height:1.3!important}
p,li{color:var(--muted);font-family:'DM Sans',sans-serif;font-size:18px;line-height:1.78}
label,[data-testid="stWidgetLabel"] p{color:var(--ink)!important;font-size:15px!important;font-weight:600!important}
.stMarkdown{color:var(--ink)}
.stCaption,small,[data-testid="stCaptionContainer"]{color:#bdb5a8!important;font-size:13px!important}
hr{border-color:var(--line);margin:1.6rem 0}
/* Cinematic museum hero: classical gallery, pottery and warm spotlights */
.hero{position:relative;isolation:isolate;overflow:hidden;min-height:510px;padding:clamp(38px,5vw,72px);margin:8px 0 34px;border:1px solid var(--line);border-radius:18px;background-color:#090807;background-image:linear-gradient(90deg,rgba(5,5,5,.98) 0%,rgba(5,5,5,.91) 38%,rgba(5,5,5,.28) 100%),url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNDAwIiBoZWlnaHQ9IjYyMCIgdmlld0JveD0iMCAwIDE0MDAgNjIwIj4KPGRlZnM+CiA8bGluZWFyR3JhZGllbnQgaWQ9ImJnIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIHN0b3AtY29sb3I9IiMyOTIzMWEiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMwODA4MDciLz48L2xpbmVhckdyYWRpZW50PgogPHJhZGlhbEdyYWRpZW50IGlkPSJnbG93Ij48c3RvcCBzdG9wLWNvbG9yPSIjZDZhNzVkIiBzdG9wLW9wYWNpdHk9Ii40MiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2Q2YTc1ZCIgc3RvcC1vcGFjaXR5PSIwIi8+PC9yYWRpYWxHcmFkaWVudD4KIDxsaW5lYXJHcmFkaWVudCBpZD0iZ29sZCIgeDI9IjEiIHkyPSIxIj48c3RvcCBzdG9wLWNvbG9yPSIjZDdiNzdkIi8+PHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiM4YTYzMzIiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMzYzJiMTkiLz48L2xpbmVhckdyYWRpZW50PgogPGZpbHRlciBpZD0iYmx1ciI+PGZlR2F1c3NpYW5CbHVyIHN0ZERldmlhdGlvbj0iMjgiLz48L2ZpbHRlcj4KPC9kZWZzPgo8cmVjdCB3aWR0aD0iMTQwMCIgaGVpZ2h0PSI2MjAiIGZpbGw9InVybCgjYmcpIi8+CjxlbGxpcHNlIGN4PSIxMDIwIiBjeT0iMTIwIiByeD0iNDAwIiByeT0iMjcwIiBmaWxsPSJ1cmwoI2dsb3cpIiBmaWx0ZXI9InVybCgjYmx1cikiLz4KPHBhdGggZD0iTTY4MCA2MjBWMjMwUTY4MCAzNSAxMDQwIDM1UTE0MDAgMzUgMTQwMCAyMzBWNjIwWiIgZmlsbD0iIzA4MDgwNyIgc3Ryb2tlPSIjNmM1MjMwIiBzdHJva2Utd2lkdGg9IjciIG9wYWNpdHk9Ii44Ii8+CjxwYXRoIGQ9Ik03MzUgNjIwVjI0NVE3MzUgOTUgMTA0MCA5NVExMzQ1IDk1IDEzNDUgMjQ1VjYyMCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjYjE4YTUwIiBzdHJva2Utb3BhY2l0eT0iLjQyIiBzdHJva2Utd2lkdGg9IjMiLz4KPGcgb3BhY2l0eT0iLjciIHN0cm9rZT0iI2IxOGE1MCIgc3Ryb2tlLXdpZHRoPSI0Ij48cGF0aCBkPSJNNzg1IDQyMEgxMzAwTTc2MCA1MTVIMTMzMCIvPjwvZz4KPCEtLSBkaXNwbGF5IHBsaW50aHMgLS0+CjxnIGZpbGw9IiMyODIyMWEiIHN0cm9rZT0iIzhmNmQzZSIgc3Ryb2tlLXdpZHRoPSIzIj48cmVjdCB4PSI4MTAiIHk9IjQyMCIgd2lkdGg9IjExNSIgaGVpZ2h0PSI5MCIvPjxyZWN0IHg9IjEwMzUiIHk9IjM2MCIgd2lkdGg9IjEzNSIgaGVpZ2h0PSIxNTUiLz48cmVjdCB4PSIxMjEwIiB5PSI0MzAiIHdpZHRoPSI5NSIgaGVpZ2h0PSI4MCIvPjwvZz4KPCEtLSBhbXBob3JhIC0tPgo8ZyB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDg4IDI3MCkiPgogPHBhdGggZD0iTS0zMiAtODhRLTM4IC0xMTUgLTIwIC0xMzBIMjBRMzggLTExNSAzMiAtODhMNDggLTUyUTYwIC0yMiA0OSAyM0wzNSAxMDVRMCAxMzIgLTM1IDEwNUwtNDkgMjNRLTYwIC0yMiAtNDggLTUyWiIgZmlsbD0idXJsKCNnb2xkKSIgc3Ryb2tlPSIjZTFjMThhIiBzdHJva2Utd2lkdGg9IjQiLz4KIDxwYXRoIGQ9Ik0tMzIgLTc4US05MSAtOTggLTgyIC0yMFEtNzggMjMgLTUwIDE4TTMyIC03OFE5MSAtOTggODIgLTIwUTc4IDIzIDUwIDE4IiBmaWxsPSJub25lIiBzdHJva2U9IiNiODhhNGIiIHN0cm9rZS13aWR0aD0iMTMiLz4KIDxwYXRoIGQ9Ik0tMzkgLTUwSDM5TS00NyA1SDQ3TS0zOSA1M0gzOSIgc3Ryb2tlPSIjMzMyNDE2IiBzdHJva2Utd2lkdGg9IjciIG9wYWNpdHk9Ii44NSIvPgogPHBhdGggZD0iTS0yNSAtMjVRMCAtNSAyNSAtMjVNLTI1IDI3UTAgNDggMjUgMjciIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2UzYzE4YSIgc3Ryb2tlLXdpZHRoPSIzIiBvcGFjaXR5PSIuNzUiLz4KPC9nPgo8IS0tIHNtYWxsIGFydGlmYWN0cyAtLT4KPGcgZmlsbD0iIzk4NzA0NCIgc3Ryb2tlPSIjZDJhZTczIiBzdHJva2Utd2lkdGg9IjMiPjxwYXRoIGQ9Ik04NTUgMzkwcS0xOCAtMjUgLTUgLTUzbDEyIC0xNWgyOGwxMiAxNXExMyAyOCAtNSA1M2wtNSAzMGgtMzJ6Ii8+PHBhdGggZD0iTTEyNDAgNDAwcS0xNSAtMjIgLTQgLTQ1bDEwIC0xM2gyMmwxMCAxM3ExMSAyMyAtNCA0NWwtNCAyNGgtMjZ6Ii8+PC9nPgo8ZyBmaWxsPSIjZDViNTdjIiBvcGFjaXR5PSIuMjIiPjxjaXJjbGUgY3g9Ijg1MCIgY3k9IjExMCIgcj0iMyIvPjxjaXJjbGUgY3g9IjEyNjAiIGN5PSIxODAiIHI9IjQiLz48Y2lyY2xlIGN4PSI5MzAiIGN5PSIyNjAiIHI9IjIiLz48Y2lyY2xlIGN4PSIxMTgwIiBjeT0iODAiIHI9IjMiLz48L2c+Cjwvc3ZnPg==');background-size:cover;background-position:center;display:flex;flex-direction:column;justify-content:center;box-shadow:0 24px 75px rgba(0,0,0,.42)}
.hero:after{content:"";position:absolute;inset:0;z-index:-1;background:linear-gradient(110deg,transparent 35%,rgba(224,193,138,.09) 52%,transparent 68%);transform:translateX(-110%);animation:heroSweep 18s ease-in-out infinite}
@keyframes heroSweep{0%,38%{transform:translateX(-110%)}75%,100%{transform:translateX(110%)}}
.hero-kicker,.eyebrow,.gold-label{font-family:'DM Sans',sans-serif;text-transform:uppercase;font-size:14px;letter-spacing:2px;font-weight:700}
.hero-kicker{color:var(--accent2)}
.hero-title{color:#f7f1e7;font-family:'Manrope',sans-serif;font-size:clamp(48px,5.2vw,70px);font-weight:700;line-height:1.08;letter-spacing:-1.8px;max-width:780px;margin-top:19px;text-shadow:0 3px 24px rgba(0,0,0,.45)}
.hero-subtitle{color:#eee7db;font-size:19px;margin-top:20px;max-width:690px;line-height:1.75}
.hero-line{height:3px;width:70px;background:var(--accent);margin-top:28px;border-radius:5px}
/* Studio banner uses ancient pottery display photography, not religious imagery */
.studio-banner{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:16px;padding:34px 38px;margin:4px 0 22px;min-height:230px;background-color:#100e0b;background-image:linear-gradient(90deg,rgba(7,7,7,.96),rgba(7,7,7,.83) 42%,rgba(7,7,7,.18)),url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNDAwIiBoZWlnaHQ9IjQyMCIgdmlld0JveD0iMCAwIDE0MDAgNDIwIj4KPGRlZnM+PGxpbmVhckdyYWRpZW50IGlkPSJiIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIHN0b3AtY29sb3I9IiMyNTIyMWQiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMwOTA5MDkiLz48L2xpbmVhckdyYWRpZW50PjxsaW5lYXJHcmFkaWVudCBpZD0idiI+PHN0b3Agc3RvcC1jb2xvcj0iI2Q4Yjc3YSIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iIzc0NTAyYiIvPjwvbGluZWFyR3JhZGllbnQ+PC9kZWZzPgo8cmVjdCB3aWR0aD0iMTQwMCIgaGVpZ2h0PSI0MjAiIGZpbGw9InVybCgjYikiLz4KPGcgc3Ryb2tlPSIjYjk5YTY5IiBzdHJva2Utb3BhY2l0eT0iLjY1IiBmaWxsPSIjMTcxNTEyIiBzdHJva2Utd2lkdGg9IjMiPgogPHJlY3QgeD0iOTAiIHk9IjU1IiB3aWR0aD0iMTcwIiBoZWlnaHQ9IjExMCIgcng9IjciLz48cmVjdCB4PSIzODAiIHk9IjI1IiB3aWR0aD0iMTcwIiBoZWlnaHQ9IjExMCIgcng9IjciLz48cmVjdCB4PSI4NTAiIHk9IjM1IiB3aWR0aD0iMTcwIiBoZWlnaHQ9IjExMCIgcng9IjciLz48cmVjdCB4PSIxMTQwIiB5PSI3MCIgd2lkdGg9IjE3MCIgaGVpZ2h0PSIxMTAiIHJ4PSI3Ii8+CjwvZz4KPGcgc3Ryb2tlPSIjZDdiNzdkIiBzdHJva2Utd2lkdGg9IjMiIGZpbGw9Im5vbmUiIG9wYWNpdHk9Ii44Ij48cGF0aCBkPSJNMTc1IDE2NUw2NzAgMjQ1TDQ2NSAxMzVNNDY1IDEzNUw3MDAgMjQ1TDkzNSAxNDVNOTM1IDE0NUw3MDAgMjQ1TDEyMjUgMTgwTTE3NSAxNjVMNzAwIDI0NUwxMjI1IDE4MCIvPjwvZz4KPGcgZmlsbD0iI2Q3Yjc3ZCI+PGNpcmNsZSBjeD0iMTc1IiBjeT0iMTY1IiByPSI2Ii8+PGNpcmNsZSBjeD0iNDY1IiBjeT0iMTM1IiByPSI2Ii8+PGNpcmNsZSBjeD0iOTM1IiBjeT0iMTQ1IiByPSI2Ii8+PGNpcmNsZSBjeD0iMTIyNSIgY3k9IjE4MCIgcj0iNiIvPjwvZz4KPGcgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNzAwIDIwNSkiPgogPHBhdGggZD0iTS01MCAtNzBRLTU4IC0xMDAgLTI1IC0xMTVIMjVRNTggLTEwMCA1MCAtNzBMNzUgLTIwUTg1IDIwIDYwIDY1TDQ1IDE0NVEwIDE3MCAtNDUgMTQ1TC02MCA2NVEtODUgMjAgLTc1IC0yMFoiIGZpbGw9InVybCgjdikiIHN0cm9rZT0iI2UyYzI4YiIgc3Ryb2tlLXdpZHRoPSI0Ii8+CiA8cGF0aCBkPSJNLTQ4IC02MFEtMTM1IC05MCAtMTEyIDBRLTEwMCA0NSAtNjYgMjhNNDggLTYwUTEzNSAtOTAgMTEyIDBRMTAwIDQ1IDY2IDI4IiBmaWxsPSJub25lIiBzdHJva2U9IiNiZDk0NTkiIHN0cm9rZS13aWR0aD0iMTQiLz4KIDxwYXRoIGQ9Ik0tNjAgLTI1SDYwTS02NSA0MEg2NU0tNDUgOTBINDUiIHN0cm9rZT0iIzMzMjQxNiIgc3Ryb2tlLXdpZHRoPSI4Ii8+CjwvZz4KPGcgZmlsbD0iI2UxYzE4YSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE1IiBsZXR0ZXItc3BhY2luZz0iMyI+PHRleHQgeD0iMTEwIiB5PSIyMDUiPklNQUdFIDAxPC90ZXh0Pjx0ZXh0IHg9IjQwMCIgeT0iMTc1Ij5JTUFHRSAwMjwvdGV4dD48dGV4dCB4PSI4NzAiIHk9IjE4NSI+SU1BR0UgMDM8L3RleHQ+PHRleHQgeD0iMTE2MCIgeT0iMjIwIj5JTUFHRSAwNDwvdGV4dD48L2c+Cjwvc3ZnPg==');background-size:cover;background-position:center}
.studio-banner .eyebrow{color:var(--accent2);margin:0 0 12px}
.studio-banner-title{font-family:'Manrope',sans-serif;color:#f4eee3;font-size:clamp(32px,3.2vw,42px);font-weight:700;letter-spacing:-.8px;line-height:1.2}
.studio-banner-copy{color:#e0d9cd;font-size:18px;max-width:820px;margin-top:11px;line-height:1.7}
.eyebrow{color:var(--accent2);margin:10px 0 13px;font-size:14px;letter-spacing:2.2px}
.section-intro{color:var(--muted);font-size:18px;line-height:1.72;margin:0 0 20px;max-width:980px}
.feature-card{background:linear-gradient(145deg,rgba(31,28,23,.96),rgba(17,16,14,.96));border:1px solid var(--line);border-radius:15px;padding:23px;height:100%;box-shadow:0 12px 32px rgba(0,0,0,.22);transition:transform .22s ease,border-color .22s ease}
.feature-card:hover{transform:translateY(-2px);border-color:rgba(224,193,138,.52)}
.feature-card-title{color:var(--accent2);font-family:'Manrope',sans-serif;font-size:19px;font-weight:700;margin-bottom:8px}
.feature-card-text{color:var(--muted);font-size:15px;line-height:1.7}
.gold-label{color:var(--accent2);font-size:14px;letter-spacing:2px}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(31,28,23,.96),rgba(17,16,14,.96));border:1px solid var(--line);border-radius:13px;padding:17px 19px;box-shadow:0 8px 24px rgba(0,0,0,.2)}
[data-testid="stMetricValue"]{color:var(--accent2)!important;font-family:'Manrope',sans-serif;font-weight:700}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:14px!important;font-weight:600!important}
.stButton>button{background:linear-gradient(135deg,#a77d43,#d0ad72);color:#100e0a;border:1px solid #d9b77e;border-radius:8px;font-family:'DM Sans',sans-serif;font-weight:700;font-size:15px;padding:10px 20px;min-height:46px;transition:all .2s ease;box-shadow:0 6px 18px rgba(0,0,0,.24)}
.stButton>button:hover{background:linear-gradient(135deg,#c49a5a,#e1c28c);color:#100e0a;border-color:#ead3a8;transform:translateY(-1px)}
.stButton>button:focus{outline:2px solid rgba(224,193,138,.5);outline-offset:2px}
[data-testid="stFileUploader"]{background:rgba(25,22,18,.94);border:1px dashed rgba(196,154,90,.62);border-radius:14px;padding:18px}
[data-testid="stFileUploader"] section{background:transparent}
[data-testid="stFileUploader"] button{background:#29231a;color:var(--ink);border:1px solid var(--line)}
[data-testid="stFileUploader"] small,[data-testid="stFileUploader"] span{color:var(--muted)!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(24,21,17,.92);border-color:var(--line);border-radius:15px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:11px;overflow:hidden}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:#201d18;border-color:#554936;color:var(--ink)}
input,textarea{color:var(--ink)!important}
.stTabs [data-baseweb="tab-list"]{gap:7px;background:rgba(19,17,14,.96);padding:7px;border:1px solid var(--line);border-radius:11px}
.stTabs [data-baseweb="tab"]{height:52px;border-radius:7px;color:#d0c8bb;font-weight:600;font-size:16px;padding:0 20px}
.stTabs [aria-selected="true"]{background:#382d1e;color:#f4dfb8;border:1px solid rgba(196,154,90,.48);box-shadow:0 3px 12px rgba(0,0,0,.2)}
[data-testid="stAlert"]{border-radius:11px;background:rgba(31,27,21,.96)}
[data-testid="stAlert"] p{color:var(--ink)}
section[data-testid="stSidebar"]{background:#12100d}
.stProgress>div>div{background:linear-gradient(90deg,#9a713d,#dfbd82)}
.footer{text-align:center;padding:30px 10px 10px;border-top:1px solid var(--line);margin-top:35px}
.footer-title{font-family:'Manrope',sans-serif;color:var(--accent2);font-size:21px;font-weight:800;letter-spacing:1.5px}
.footer-text{color:var(--muted);font-size:16px;line-height:1.9;margin-top:10px}

.overview-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:34px 0 22px}
.overview-card{min-height:190px;padding:24px 22px;background:linear-gradient(145deg,rgba(35,29,21,.94),rgba(15,14,12,.98));border:1px solid var(--line);border-radius:13px;box-shadow:0 12px 30px rgba(0,0,0,.22)}
.overview-index{font-size:12px;letter-spacing:1.8px;font-weight:800;color:var(--accent2);margin-bottom:16px}
.overview-heading{font-family:'Manrope',sans-serif;font-size:21px;line-height:1.3;font-weight:750;color:var(--ink);margin-bottom:9px}
.overview-card p{font-size:16px;line-height:1.65;margin:0;color:var(--muted)}
.overview-note{display:flex;align-items:center;gap:22px;padding:22px 25px;margin:20px 0 8px;border-left:3px solid var(--accent);background:linear-gradient(90deg,rgba(128,91,43,.17),rgba(20,17,13,.35));border-radius:0 10px 10px 0}
.overview-note span{font-size:12px;letter-spacing:1.7px;font-weight:800;color:var(--accent2);white-space:nowrap}
.overview-note strong{font-family:'Manrope',sans-serif;color:#e9dfce;font-size:16px;line-height:1.6;font-weight:600}
@media(max-width:1050px){.overview-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:620px){.overview-grid{grid-template-columns:1fr}.overview-note{display:block}.overview-note strong{display:block;margin-top:9px}}

@media(max-width:768px){.block-container{padding:1rem 1rem 2rem}.hero{padding:34px 23px;min-height:370px;border-radius:14px}.hero-title{font-size:clamp(36px,9vw,48px);letter-spacing:-1px}.hero-subtitle,.section-intro{font-size:15px}.studio-banner{padding:24px 20px}.stTabs [data-baseweb="tab"]{padding:0 10px;font-size:12px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important}}

/* FINAL LAYOUT FIX: prevent horizontal clipping and keep every navigation tab visible */
*, *::before, *::after { box-sizing: border-box !important; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], section.main, .stApp {
    width: 100% !important;
    max-width: 100vw !important;
    overflow-x: clip !important;
}
.block-container {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: clamp(18px, 3vw, 52px) !important;
    padding-right: clamp(18px, 3vw, 52px) !important;
}
[data-testid="stHorizontalBlock"], [data-testid="stVerticalBlock"],
[data-testid="column"], .element-container, .stMarkdown {
    min-width: 0 !important;
    max-width: 100% !important;
}
[data-testid="stMarkdownContainer"] { overflow-wrap: anywhere; }
.hero, .studio-banner, .overview-grid, .overview-note, .feature-card {
    max-width: 100% !important;
    min-width: 0 !important;
}
.hero-title { font-size: clamp(42px, 4.2vw, 64px) !important; }
.hero-subtitle, .studio-banner-copy, .section-intro { font-size: clamp(17px, 1.25vw, 20px) !important; }
.overview-grid { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; }
.overview-card { min-width: 0 !important; }
.overview-heading { font-size: clamp(18px, 1.35vw, 22px) !important; }
.overview-card p, .feature-card-text { font-size: 16px !important; }

/* Streamlit tabs are the real navigation controls; wrap them instead of cropping them */
.stTabs, .stTabs [data-baseweb="tab-list"] {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
}
.stTabs [data-baseweb="tab-list"] {
    display: flex !important;
    flex-wrap: wrap !important;
    overflow: visible !important;
    white-space: normal !important;
    height: auto !important;
    align-items: stretch !important;
    gap: 8px !important;
}
.stTabs [data-baseweb="tab"] {
    flex: 0 1 auto !important;
    min-width: max-content !important;
    max-width: 100% !important;
    white-space: nowrap !important;
    height: auto !important;
    min-height: 50px !important;
    padding: 11px 17px !important;
    font-size: 16px !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* Keep large interactive viewers inside the viewport */
iframe, canvas, .plot-container, .js-plotly-plot, [data-testid="stPlotlyChart"] {
    max-width: 100% !important;
}
@media (max-width: 1100px) {
    .overview-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
}
@media (max-width: 700px) {
    .overview-grid { grid-template-columns: 1fr !important; }
    .stTabs [data-baseweb="tab"] {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        white-space: normal !important;
        font-size: 14px !important;
    }
    .hero { min-height: 350px !important; }
}

/* HIGH VISIBILITY PASS: larger typography and a clear navigation row below the masthead */
.main-nav-heading{font-family:'Manrope',sans-serif;color:#f5eee2;font-size:clamp(30px,3vw,42px);font-weight:800;letter-spacing:1px;margin:2px 0 3px}
.main-nav-heading span{color:#d9b77e;font-size:clamp(15px,1.35vw,19px);font-weight:700;letter-spacing:2px}
.main-nav-caption{color:#d9b77e;font-family:'DM Sans',sans-serif;font-size:15px;font-weight:800;letter-spacing:2.4px;margin:16px 0 10px}
div[data-testid="stRadio"]{width:100%;margin:0 0 28px!important}
div[data-testid="stRadio"]>label{display:none!important}
div[data-testid="stRadio"] div[role="radiogroup"]{display:flex!important;flex-wrap:wrap!important;gap:12px!important;width:100%!important;align-items:stretch!important}
div[data-testid="stRadio"] div[role="radiogroup"] label{flex:1 1 240px!important;min-width:220px!important;max-width:100%!important;min-height:66px!important;display:flex!important;align-items:center!important;justify-content:center!important;padding:14px 20px!important;border:1px solid rgba(201,169,112,.42)!important;border-radius:10px!important;background:linear-gradient(145deg,#211c14,#100f0d)!important;color:#f4eee3!important;font-size:20px!important;font-weight:800!important;line-height:1.3!important;white-space:normal!important;text-align:center!important}
div[data-testid="stRadio"] div[role="radiogroup"] label p{font-size:20px!important;color:#f4eee3!important;font-weight:800!important;line-height:1.3!important;margin:0!important}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#8f6937,#c49a5a)!important;border-color:#e0c18a!important;box-shadow:0 7px 24px rgba(196,154,90,.22)!important}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p{color:#100e0a!important}
/* Larger reading scale across every page */
h1{font-size:clamp(40px,3.4vw,54px)!important;line-height:1.15!important}
h2{font-size:clamp(34px,2.8vw,44px)!important;line-height:1.2!important}
h3{font-size:clamp(26px,2vw,32px)!important;line-height:1.25!important}
p,li{font-size:21px!important;line-height:1.75!important}
label,[data-testid="stWidgetLabel"] p{font-size:19px!important}
.stCaption,small,[data-testid="stCaptionContainer"]{font-size:16px!important}
.eyebrow,.hero-kicker,.gold-label,.overview-index,.main-nav-caption{font-size:16px!important;letter-spacing:2px!important}
.hero-title{font-size:clamp(54px,5vw,78px)!important;line-height:1.08!important}
.hero-subtitle,.studio-banner-copy,.section-intro{font-size:22px!important;line-height:1.7!important}
.studio-banner-title{font-size:clamp(38px,3.4vw,50px)!important}
.feature-card-title,.overview-heading{font-size:24px!important}
.feature-card-text,.overview-card p{font-size:19px!important;line-height:1.7!important}
.stButton>button{font-size:19px!important;min-height:54px!important;padding:12px 24px!important}
.stTabs [data-baseweb="tab"]{font-size:19px!important;min-height:58px!important;padding:13px 20px!important}
@media(max-width:700px){
 div[data-testid="stRadio"] div[role="radiogroup"] label{flex-basis:100%!important;min-width:100%!important}
 div[data-testid="stRadio"] div[role="radiogroup"] label p{font-size:18px!important}
 p,li{font-size:18px!important}
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. COLMAP + OPENMVS FUNCTIONS
# =========================================================

def read_bytes(fid, num_bytes, format_char):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise ValueError("Unexpected end of COLMAP binary file.")
    return struct.unpack("<" + format_char, data)


def analyze_colmap_model(model_path):
    model_path = Path(model_path)
    images_file = model_path / "images.bin"
    points_file = model_path / "points3D.bin"

    if not images_file.exists() or not points_file.exists():
        raise FileNotFoundError("COLMAP model files are missing.")

    with open(images_file, "rb") as fid:
        num_images = read_bytes(fid, 8, "Q")[0]

        for _ in range(num_images):
            read_bytes(fid, 4, "i")

            for _ in range(4):
                read_bytes(fid, 8, "d")

            for _ in range(3):
                read_bytes(fid, 8, "d")

            read_bytes(fid, 4, "i")

            while True:
                char = fid.read(1)
                if char == b"\x00":
                    break
                if not char:
                    raise ValueError("Invalid image name data.")

            num_points2d = read_bytes(fid, 8, "Q")[0]
            fid.seek(num_points2d * 24, 1)

    errors = []
    track_lengths = []

    with open(points_file, "rb") as fid:
        num_points = read_bytes(fid, 8, "Q")[0]

        for _ in range(num_points):
            read_bytes(fid, 8, "Q")
            read_bytes(fid, 24, "ddd")
            read_bytes(fid, 3, "BBB")

            errors.append(read_bytes(fid, 8, "d")[0])

            track_length = read_bytes(fid, 8, "Q")[0]
            track_lengths.append(track_length)

            fid.seek(track_length * 8, 1)

    return {
        "registered_images": num_images,
        "total_3d_points": num_points,
        "average_track_length": float(np.mean(track_lengths)) if track_lengths else 0,
        "mean_reprojection_error": float(np.mean(errors)) if errors else 0
    }


def run_command(command, stage, cwd=None, env=None):
    result = subprocess.run(
        [str(item) for item in command],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        env=env or os.environ.copy()
    )

    if result.returncode != 0:
        error_text = (result.stderr or result.stdout or "Unknown error")[-5000:]
        raise RuntimeError(f"{stage} failed:\n{error_text}")

    return result


def complete_existing_openmvs_reconstruction(output_dir, resolution_level=None):
    """Resume only missing OpenMVS stages in an existing reconstruction folder."""
    output_dir = Path(output_dir)
    tools = {
        "DensifyPointCloud": OPENMVS_BIN / "DensifyPointCloud.exe",
        "ReconstructMesh": OPENMVS_BIN / "ReconstructMesh.exe",
        "RefineMesh": OPENMVS_BIN / "RefineMesh.exe",
    }
    for name, executable in tools.items():
        if not executable.exists():
            raise FileNotFoundError(f"OpenMVS {name}.exe was not found.")

    scene_file = output_dir / "scene.mvs"
    dense_scene = output_dir / "scene_dense.mvs"
    dense_cloud = output_dir / "scene_dense.ply"
    mesh_scene = output_dir / "scene_dense_mesh.mvs"
    mesh_file = output_dir / "scene_dense_mesh.ply"
    refined_scene = output_dir / "scene_dense_mesh_refined.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"

    process_env = get_process_env()

    if resolution_level is None:
        resolution_level = choose_resolution_level(output_dir / "dense" / "images")

    # Resume from the earliest missing stage; keep all valid existing outputs.
    if not dense_scene.exists() or not dense_cloud.exists():
        if not scene_file.exists():
            raise FileNotFoundError(
                "The OpenMVS scene.mvs file is missing. Re-run the dense reconstruction stage from the Reconstruction Studio."
            )
        run_command([
            tools["DensifyPointCloud"], scene_file,
            "--resolution-level", str(resolution_level),
            "--number-views", "6", "--max-threads", "0"
        ], "Resuming dense point-cloud reconstruction", cwd=output_dir, env=process_env)

    if not dense_scene.exists() or not dense_cloud.exists():
        raise RuntimeError("OpenMVS did not produce both scene_dense.mvs and scene_dense.ply.")

    if not mesh_file.exists():
        run_command([
            tools["ReconstructMesh"], dense_scene,
            "-p", dense_cloud, "-o", mesh_scene
        ], "Resuming OpenMVS mesh reconstruction", cwd=output_dir, env=process_env)

    if not mesh_file.exists():
        raise RuntimeError("OpenMVS mesh reconstruction did not create scene_dense_mesh.ply.")

    if not refined_mesh.exists():
        run_command([
            tools["RefineMesh"], dense_scene,
            "-m", mesh_file, "-o", refined_scene,
            "--scales", "1", "--max-face-area", "16"
        ], "Resuming OpenMVS mesh refinement", cwd=output_dir, env=process_env)

    if not refined_mesh.exists() or refined_mesh.stat().st_size < 100:
        raise RuntimeError("OpenMVS mesh refinement did not create a usable refined mesh.")

    return refined_mesh


def render_approximate_mesh_preview(mesh_path, chart_key="archa_approximate_mesh"):
    """Render the saved Poisson mesh in the current workspace and viewer."""
    mesh_path = Path(mesh_path)
    if not mesh_path.exists() or mesh_path.stat().st_size < 100:
        st.warning("The mesh file is missing or empty. Generate the approximate mesh again.")
        return False

    loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = [g for g in loaded.geometry.values() if hasattr(g, "faces") and len(g.faces)]
        if not geometries:
            st.warning("The saved mesh contains no displayable triangles.")
            return False
        mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = loaded

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if len(vertices) == 0 or len(faces) == 0:
        st.warning("The saved mesh contains no displayable vertices or triangles.")
        return False

    # Keep the browser preview responsive for unusually large meshes.
    if len(faces) > 250000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=250000)
            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.faces)
        except Exception:
            pass

    fig = go.Figure(data=[go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#b87945", opacity=1, flatshading=False,
        lighting=dict(ambient=0.48, diffuse=0.82, specular=0.38, roughness=0.7, fresnel=0.12),
        lightposition=dict(x=100, y=140, z=180),
        name="Approximate artifact mesh"
    )])
    fig.update_layout(
        title="Approximate 3D Artifact Mesh",
        paper_bgcolor="#0b0b0a", plot_bgcolor="#11110f",
        font=dict(color="#eee7dc"),
        scene=dict(
            bgcolor="#11110f", aspectmode="data",
            xaxis=dict(title="X", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f"),
            yaxis=dict(title="Y", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f"),
            zaxis=dict(title="Z", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f")
        ),
        height=650, margin=dict(l=0, r=0, t=48, b=0)
    )
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True, "responsive": True}, key=chart_key)
    c1, c2 = st.columns(2)
    c1.metric("Mesh vertices", f"{len(vertices):,}")
    c2.metric("Mesh triangles", f"{len(faces):,}")
    return True


def export_glb_from_existing_openmvs(output_dir):
    """Export GLB from an existing refined OpenMVS mesh."""

    output_dir = Path(output_dir)

    dense_scene = output_dir / "scene_dense.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"
    glb_path = output_dir / "artifact_textured.glb"

    # Resume any missing OpenMVS stages instead of failing on a partial run.
    complete_existing_openmvs_reconstruction(output_dir)

    return run_texture_to_glb(
        dense_scene,
        refined_mesh,
        glb_path,
        cwd=output_dir,
        env=get_process_env()
    )


def run_openmvs_pipeline(image_folder, model_folder, reconstruction_id):
    image_folder = Path(image_folder)
    model_folder = Path(model_folder)

    output_dir = OUTPUT_DIR / f"openmvs_{reconstruction_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    dense_dir = output_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    interface_tool = OPENMVS_BIN / "InterfaceCOLMAP.exe"

    if not image_folder.exists() or not model_folder.exists():
        raise FileNotFoundError("Required image or COLMAP folder is missing.")

    if not COLMAP_EXE.exists():
        raise FileNotFoundError("COLMAP executable was not found.")

    if not interface_tool.exists():
        raise FileNotFoundError("InterfaceCOLMAP was not found in the OpenMVS installation.")

    process_env = get_process_env()

    run_command([
        COLMAP_EXE, "image_undistorter",
        "--image_path", image_folder,
        "--input_path", model_folder,
        "--output_path", dense_dir,
        "--output_type", "COLMAP"
    ], "COLMAP image undistortion", cwd=output_dir, env=process_env)

    scene_file = output_dir / "scene.mvs"

    run_command([
        interface_tool,
        "-i", dense_dir,
        "-o", scene_file,
        "--image-folder", dense_dir / "images"
    ], "OpenMVS import", cwd=output_dir, env=process_env)

    glb_path = run_openmvs_dense_stages(
        output_dir,
        process_env,
        choose_resolution_level(image_folder)
    )

    return {
        "output_dir": str(output_dir),
        "dense_cloud": str(output_dir / "scene_dense.ply"),
        "mesh": str(output_dir / "scene_dense_mesh_refined.ply"),
        "textured_scene": str(glb_path),
        "glb_path": str(glb_path)
    }


def find_existing_openmvs_folders():
    found = []

    for folder in OUTPUT_DIR.glob("openmvs_*"):
        if not folder.is_dir():
            continue

        dense_scene = folder / "scene_dense.mvs"
        refined_mesh = folder / "scene_dense_mesh_refined.ply"
        glb = folder / "artifact_textured.glb"

        if dense_scene.exists() and refined_mesh.exists():
            found.append({
                "folder": folder,
                "dense_scene": dense_scene,
                "refined_mesh": refined_mesh,
                "glb": glb
            })

    return sorted(
        found,
        key=lambda item: item["folder"].stat().st_mtime,
        reverse=True
    )



def _read_glb_chunks(glb_path):
    """Read the JSON and BIN chunks from a binary glTF (GLB) file."""
    data = Path(glb_path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("The exported model is not a valid GLB file.")

    version, total_length = struct.unpack_from("<II", data, 4)
    if version != 2 or total_length > len(data):
        raise ValueError("Unsupported or incomplete GLB file.")

    offset = 12
    json_doc = None
    binary_chunk = b""
    while offset + 8 <= total_length:
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset:offset + chunk_length]
        if len(chunk_data) != chunk_length:
            raise ValueError("The GLB contains a truncated chunk.")
        offset += chunk_length

        if chunk_type == 0x4E4F534A:  # JSON
            import json
            json_doc = json.loads(chunk_data.decode("utf-8").rstrip("\x00 "))
        elif chunk_type == 0x004E4942:  # BIN
            binary_chunk = chunk_data

    if not isinstance(json_doc, dict):
        raise ValueError("The GLB has no valid JSON document.")
    return json_doc, binary_chunk


def embed_glb_image_textures(glb_path):
    """
    Convert external/data-URI glTF image references into GLB bufferViews.
    This is important because the viewer loads the GLB through a data URL;
    relative image URIs are not reliably resolvable from that URL.
    """
    import json
    import mimetypes
    from urllib.parse import unquote, urlparse
    from pathlib import Path

    glb_path = Path(glb_path)
    json_doc, binary_chunk = _read_glb_chunks(glb_path)
    images = json_doc.get("images", [])
    if not images:
        return glb_path

    bin_data = bytearray(binary_chunk)
    buffer_views = json_doc.setdefault("bufferViews", [])
    buffers = json_doc.setdefault("buffers", [{"byteLength": len(bin_data)}])
    if not buffers:
        buffers.append({"byteLength": len(bin_data)})

    changed = False
    for image_index, image in enumerate(images):
        if not isinstance(image, dict) or "bufferView" in image:
            continue

        uri = image.get("uri")
        if not isinstance(uri, str) or not uri:
            continue

        mime_type = image.get("mimeType")
        image_bytes = None

        if uri.startswith("data:"):
            header, encoded_data = uri.split(",", 1)
            if ";base64" in header:
                import base64
                image_bytes = base64.b64decode(encoded_data)
            else:
                from urllib.parse import unquote_to_bytes
                image_bytes = unquote_to_bytes(encoded_data)
            if not mime_type and ":" in header:
                mime_type = header[5:].split(";", 1)[0]
        else:
            parsed = urlparse(uri)
            if parsed.scheme or parsed.netloc:
                raise ValueError(
                    f"Texture image {image_index + 1} uses a remote URI. "
                    "Download that image into the reconstruction folder before packaging."
                )
            relative_name = unquote(parsed.path)
            image_path = (glb_path.parent / relative_name).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Texture image referenced by the GLB is missing: {image_path}"
                )
            image_bytes = image_path.read_bytes()
            if not mime_type:
                mime_type = mimetypes.guess_type(str(image_path))[0]

        if not image_bytes:
            raise ValueError(f"Texture image {image_index + 1} is empty.")
        if not mime_type:
            mime_type = "image/png"

        # GLB binary data and bufferView offsets must be 4-byte aligned.
        while len(bin_data) % 4:
            bin_data.append(0)
        byte_offset = len(bin_data)
        bin_data.extend(image_bytes)

        buffer_views.append({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(image_bytes)
        })
        image.pop("uri", None)
        image["bufferView"] = len(buffer_views) - 1
        image["mimeType"] = mime_type
        changed = True

    if not changed:
        return glb_path

    # Update the single GLB buffer to include the newly embedded image data.
    if len(buffers) != 1:
        raise ValueError("Cannot safely repack a GLB with multiple external buffers.")
    buffers[0]["byteLength"] = len(bin_data)

    json_bytes = json.dumps(json_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    while len(bin_data) % 4:
        bin_data.append(0)

    json_chunk_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_chunk_header = struct.pack("<II", len(bin_data), 0x004E4942)
    total_length = 12 + len(json_chunk_header) + len(json_bytes) + len(bin_chunk_header) + len(bin_data)

    rebuilt = (
        b"glTF"
        + struct.pack("<II", 2, total_length)
        + json_chunk_header + json_bytes
        + bin_chunk_header + bytes(bin_data)
    )

    # Write atomically so an interrupted write cannot corrupt the exported model.
    temp_path = glb_path.with_suffix(".embedded.tmp")
    temp_path.write_bytes(rebuilt)
    temp_path.replace(glb_path)
    return glb_path


def glb_has_embedded_basecolor_texture(glb_path):
    """Return True only if a material used by geometry references an embedded image."""
    try:
        document, _ = _read_glb_chunks(glb_path)
    except Exception:
        return False

    images = document.get("images", [])
    textures = document.get("textures", [])
    materials = document.get("materials", [])
    if not images or not textures or not materials:
        return False

    embedded_images = {
        index for index, image in enumerate(images)
        if isinstance(image, dict) and isinstance(image.get("bufferView"), int)
        and isinstance(image.get("mimeType"), str)
    }
    if not embedded_images:
        return False

    textured_materials = set()
    for material_index, material in enumerate(materials):
        pbr = material.get("pbrMetallicRoughness", {}) if isinstance(material, dict) else {}
        texture_info = pbr.get("baseColorTexture", {}) if isinstance(pbr, dict) else {}
        texture_index = texture_info.get("index") if isinstance(texture_info, dict) else None
        if isinstance(texture_index, int) and 0 <= texture_index < len(textures):
            source_index = textures[texture_index].get("source")
            if source_index in embedded_images:
                textured_materials.add(material_index)

    if not textured_materials:
        return False

    # Ensure at least one actual mesh primitive uses one of those textured materials.
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("material") in textured_materials:
                return True
    return False


def render_glb_viewer(glb_path):
    glb_path = Path(glb_path)

    if not glb_path.exists():
        st.error("The textured 3D model could not be found.")
        return

    raw_glb = glb_path.read_bytes()
    if len(raw_glb) < 1000 or raw_glb[:4] != b"glTF":
        st.error("The saved model is not a valid GLB file. Run texture mapping again for this reconstruction.")
        return

    # Confirm that trimesh can parse the exported GLB before embedding it.
    try:
        _check_scene = trimesh.load(str(glb_path), force="scene", process=False)
        if not isinstance(_check_scene, trimesh.Scene) or not _check_scene.geometry:
            st.error("The GLB file contains no readable 3D geometry.")
            return
        _has_embedded_texture = glb_has_embedded_basecolor_texture(glb_path)
        if not _has_embedded_texture:
            st.error(
                "This GLB has geometry but no embedded photo texture. The white appearance is not a viewer colour setting; "
                "the OpenMVS texture atlas was not included. Return to Dense Reconstruction and regenerate the photo texture."
            )
            return
    except Exception as _glb_error:
        st.error(f"The GLB model could not be parsed: {_glb_error}")
        return

    # Show a matte, double-sided copy so the photo texture is not rendered black.
    display_path = fix_glb_materials(glb_path)
    encoded = base64.b64encode(display_path.read_bytes()).decode("ascii")

    html = f"""
    <script type="module"
      src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js">
    </script>

    <style>
      html,body {{
        margin:0;
        padding:0;
        background:#17231f;
      }}

      model-viewer {{
        width:100%;
        height: min(72vh, 760px);
        min-height:520px;
        background:radial-gradient(ellipse at 50% 35%,#343a31 0%,#1b211d 58%,#111614 100%);
        --poster-color:#171d19;
        --progress-bar-color:#c5a16a;
        --progress-mask:#1a211d;
        outline:none;
      }}

      .hint {{
        font:12px Arial,sans-serif;
        color:#e5c59e;
        text-align:center;
        padding:8px;
      }}
    </style>

    <model-viewer
      src="data:model/gltf-binary;base64,{encoded}"
      camera-controls
      touch-action="pan-y"
      auto-rotate
      rotation-per-second="12deg"
      shadow-intensity="0.8"
      exposure="1.15"
      environment-image="neutral"
      tone-mapping="neutral"
      shadow-softness="0.75"
      camera-orbit="0deg 75deg auto"
      min-camera-orbit="auto 10deg auto"
      max-camera-orbit="auto 170deg auto"
      interaction-prompt="auto"
      loading="eager"
      reveal="auto"
      alt="Interactive textured archaeological artifact">
      <div slot="progress-bar" class="progress-bar"><div class="update-bar"></div></div>
    </model-viewer>

    <script>
      // Keep the photograph texture matte, without an extra material tint.
      const archaViewer = document.querySelector('model-viewer');
      archaViewer.addEventListener('load', () => {{
        try {{
          const materials = archaViewer.model.materials || [];
          for (const material of materials) {{
            const pbr = material.pbrMetallicRoughness;
            if (pbr) {{
              pbr.setBaseColorFactor([1, 1, 1, 1]);
              pbr.setMetallicFactor(0.0);
              pbr.setRoughnessFactor(0.9);
            }}
          }}
        }} catch (error) {{
          console.warn('ARCHA material display adjustment:', error);
        }}
      }});
    </script>

    <div class="hint">
      Drag to rotate · Scroll or pinch to zoom · Touch to inspect
    </div>
    """

    components.html(html, height=720, scrolling=False)


def load_mesh_bounds(model_path):
    loaded = trimesh.load(
        str(model_path),
        force="scene",
        process=False
    )

    if isinstance(loaded, trimesh.Scene):
        bounds = loaded.bounds
        geometries = list(loaded.geometry.values())

        vertex_count = sum(
            len(g.vertices)
            for g in geometries
            if hasattr(g, "vertices")
        )

        face_count = sum(
            len(g.faces)
            for g in geometries
            if hasattr(g, "faces")
        )

    else:
        bounds = loaded.bounds
        vertex_count = len(loaded.vertices)
        face_count = len(loaded.faces) if hasattr(loaded, "faces") else 0

    if bounds is None or not np.isfinite(bounds).all():
        raise ValueError("Could not calculate valid model dimensions.")

    dimensions = np.asarray(bounds[1] - bounds[0], dtype=float)

    return dimensions, vertex_count, face_count



def load_combined_triangle_mesh(model_path):
    """Load a mesh/GLB scene as one triangle mesh for measurement and analysis."""
    loaded = trimesh.load(str(model_path), force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        try:
            mesh = loaded.dump(concatenate=True)
        except Exception:
            geometries = [g for g in loaded.geometry.values() if hasattr(g, "faces") and len(g.faces)]
            if not geometries:
                raise ValueError("The selected model contains no triangle geometry.")
            mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = loaded
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise ValueError("The selected model contains no triangle faces.")
    return mesh


def render_measurement_panel(model_path, key_suffix="main"):
    """Show model-space bounds and optional single-reference physical calibration."""
    dimensions, vertex_count, face_count = load_mesh_bounds(model_path)
    st.subheader("Artifact Model Measurements")
    st.markdown(
        "Enter one known measurement taken from the physical artifact to convert "
        "the reconstructed model's scale into estimated real-world dimensions."
    )
    unit_choice = st.selectbox(
        "Measurement display",
        ["Model units", "Centimetres (calibrated)", "Millimetres (calibrated)"],
        key=f"dimension_unit_choice_{key_suffix}"
    )
    axis_names = ["X", "Y", "Z"]
    raw_dim = st.selectbox(
        "Axis corresponding to your known reference measurement",
        axis_names, key=f"calibration_axis_{key_suffix}"
    )
    known_value = st.number_input(
        "Known real-world measurement in centimetres (0 = not calibrated)",
        min_value=0.0, value=0.0, step=0.1,
        help="Measure the same axis on the physical artifact. A single reference sets the scale for all three axes.",
        key=f"known_measurement_cm_{key_suffix}"
    )
    axis_index = axis_names.index(raw_dim)
    calibrated = known_value > 0 and dimensions[axis_index] > 0
    if unit_choice == "Model units" or not calibrated:
        display = dimensions.copy()
        unit_label = "model units"
        if unit_choice != "Model units" and not calibrated:
            st.info("Enter a known physical measurement to enable calibrated centimetres or millimetres.")
    else:
        scale_cm = known_value / dimensions[axis_index]
        display = dimensions * scale_cm
        if unit_choice == "Millimetres (calibrated)":
            display = display * 10
            unit_label = "mm"
        else:
            unit_label = "cm"
        st.success(f"Scale calibrated from the {raw_dim}-axis reference. Estimated dimensions assume the reference is measured along the matching model axis.")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"X dimension ({unit_label})", f"{display[0]:.3f}")
    c2.metric(f"Y dimension ({unit_label})", f"{display[1]:.3f}")
    c3.metric(f"Z dimension ({unit_label})", f"{display[2]:.3f}")
    st.caption(f"Geometry: {vertex_count:,} vertices · {face_count:,} faces. Without a physical reference, dimensions are model units, not verified centimetres.")


def render_3d_surface_anomaly_map(model_path, chart_key="archa_surface_anomaly_3d"):
    """Visualize high-angle mesh discontinuities as inspection candidates, not confirmed cracks."""
    mesh = load_combined_triangle_mesh(model_path)
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if len(faces) > 180000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=180000)
            vertices = np.asarray(mesh.vertices, dtype=float)
            faces = np.asarray(mesh.faces, dtype=int)
        except Exception:
            pass
    face_colors = np.tile(np.array([177, 126, 69, 255], dtype=np.uint8), (len(faces), 1))
    try:
        adjacency = np.asarray(mesh.face_adjacency, dtype=int)
        angles = np.asarray(mesh.face_adjacency_angles, dtype=float)
        valid = np.isfinite(angles)
        angles = angles[valid]
        adjacency = adjacency[valid]
        if len(angles):
            p90 = float(np.percentile(angles, 90))
            p97 = float(np.percentile(angles, 97))
            amber_threshold = max(np.deg2rad(18), p90)
            red_threshold = max(np.deg2rad(35), p97)
            amber_faces = set(adjacency[angles >= amber_threshold].reshape(-1).tolist())
            red_faces = set(adjacency[angles >= red_threshold].reshape(-1).tolist())
            for idx in amber_faces:
                if 0 <= idx < len(face_colors):
                    face_colors[idx] = [222, 157, 65, 255]
            for idx in red_faces:
                if 0 <= idx < len(face_colors):
                    face_colors[idx] = [220, 65, 55, 255]
            red_count = len(red_faces)
            amber_count = max(0, len(amber_faces) - red_count)
        else:
            red_count = amber_count = 0
    except Exception:
        red_count = amber_count = 0
    fig = go.Figure(data=[go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        facecolor=[f"rgba({r},{g},{b},{a/255:.3f})" for r, g, b, a in face_colors],
        flatshading=False, opacity=1,
        lighting=dict(ambient=0.5, diffuse=0.82, specular=0.35, roughness=0.72),
        name="Surface inspection candidates"
    )])
    fig.update_layout(
        title="3D Surface Inspection Map", paper_bgcolor="#0b0b0a", plot_bgcolor="#11110f",
        font=dict(color="#eee7dc"),
        scene=dict(bgcolor="#11110f", aspectmode="data",
            xaxis=dict(title="X", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f"),
            yaxis=dict(title="Y", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f"),
            zaxis=dict(title="Z", backgroundcolor="#11110f", gridcolor="#39332a", color="#c9b99f")),
        height=620, margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(font=dict(color="#eee7dc"))
    )
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True, "responsive": True}, key=chart_key)
    a, b = st.columns(2)
    a.metric("High-angle regions · red", f"{red_count:,} faces")
    b.metric("Surface transitions · amber", f"{amber_count:,} faces")
    st.caption("These colours identify geometric discontinuities and sharp surface transitions for human inspection. They are screening indicators only; mesh noise, missing data and normal surface details can also trigger highlights. They are not confirmed cracks or a validated conservation diagnosis.")

def get_process_env():
    env = os.environ.copy()

    if QT_PLUGINS.exists():
        env["QT_PLUGIN_PATH"] = str(QT_PLUGINS)

    if QT_PLATFORMS.exists():
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(QT_PLATFORMS)

    return env


def choose_resolution_level(image_folder):
    """
    Small images (for example 512 px renders) must be processed at full
    resolution. Large photographs can be halved to save time.
    """
    try:
        for path in sorted(Path(image_folder).glob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            image = cv2.imread(str(path))

            if image is not None:
                return 0 if max(image.shape[:2]) <= 1000 else 1
    except Exception:
        pass

    return 1


def run_texture_to_glb(dense_scene, mesh_path, glb_path, cwd, env=None):
    """
    Texture the mesh and export a GLB with the photo texture embedded.
    First try with a neutral colour for unseen faces; if this OpenMVS
    version does not know that option, retry without it.
    """
    texture_exe = OPENMVS_BIN / "TextureMesh.exe"

    if not texture_exe.exists():
        raise FileNotFoundError("OpenMVS TextureMesh tool was not found.")

    base_command = [
        texture_exe,
        dense_scene,
        "-m", mesh_path,
        "-o", glb_path,
        "--export-type", "glb",
        "--global-seam-leveling", "0",
        "--local-seam-leveling", "0"
    ]

    try:
        run_command(
            base_command + ["--empty-color", EMPTY_FACE_COLOR],
            "Texture mapping and GLB export",
            cwd=cwd,
            env=env
        )
    except RuntimeError:
        run_command(
            base_command,
            "Texture mapping and GLB export",
            cwd=cwd,
            env=env
        )

    glb_path = Path(glb_path)

    if not glb_path.exists() or glb_path.stat().st_size < 1000:
        raise RuntimeError("The textured 3D model could not be exported.")

    embed_glb_image_textures(glb_path)

    if not glb_has_embedded_basecolor_texture(glb_path):
        raise RuntimeError(
            "OpenMVS exported geometry without an embedded photo texture. "
            "Verify that the undistorted photographs are available to "
            "scene_dense.mvs, then repeat the texture stage."
        )

    return glb_path


def run_openmvs_dense_stages(output_dir, env, resolution_level):
    """
    Dense point cloud -> mesh -> refined mesh -> textured GLB.
    Starts from an existing scene.mvs (the COLMAP import).
    """
    output_dir = Path(output_dir)
    scene_file = output_dir / "scene.mvs"

    if not scene_file.exists():
        raise FileNotFoundError(
            "scene.mvs was not found, so this model cannot be rebuilt."
        )

    densify = OPENMVS_BIN / "DensifyPointCloud.exe"
    reconstruct = OPENMVS_BIN / "ReconstructMesh.exe"
    refine = OPENMVS_BIN / "RefineMesh.exe"

    for tool in (densify, reconstruct, refine):
        if not tool.exists():
            raise FileNotFoundError(f"{tool.name} was not found.")

    dense_scene = output_dir / "scene_dense.mvs"
    dense_cloud = output_dir / "scene_dense.ply"
    mesh_scene = output_dir / "scene_dense_mesh.mvs"
    mesh_file = output_dir / "scene_dense_mesh.ply"
    refined_scene = output_dir / "scene_dense_mesh_refined.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"
    glb_path = output_dir / "artifact_textured.glb"

    run_command([
        densify,
        scene_file,
        "--resolution-level", str(resolution_level),
        "--number-views", "6",
        "--max-threads", "0"
    ], "Dense reconstruction", cwd=output_dir, env=env)

    run_command([
        reconstruct,
        dense_scene,
        "-p", dense_cloud,
        "-o", mesh_scene
    ], "Mesh reconstruction", cwd=output_dir, env=env)

    run_command([
        refine,
        dense_scene,
        "-m", mesh_file,
        "-o", refined_scene,
        "--scales", "1",
        "--max-face-area", "16"
    ], "Mesh refinement", cwd=output_dir, env=env)

    return run_texture_to_glb(
        dense_scene,
        refined_mesh,
        glb_path,
        cwd=output_dir,
        env=env
    )


def list_saved_openmvs_folders():
    """Saved OpenMVS reconstructions that can be rebuilt, newest first."""
    folders = [
        folder for folder in OUTPUT_DIR.glob("openmvs_*")
        if folder.is_dir() and (folder / "scene.mvs").exists()
    ]

    return sorted(
        folders,
        key=lambda folder: folder.stat().st_mtime,
        reverse=True
    )


def fix_glb_materials(glb_path):
    """
    Some exporters leave the glTF material fully metallic, which makes a
    photo-textured object render black. Rewrite it as a matte, double-sided
    surface. Returns the fixed copy (or the original if anything fails).
    """
    glb_path = Path(glb_path)
    fixed_path = glb_path.with_name(glb_path.stem + "_fixed.glb")

    if (
        fixed_path.exists()
        and fixed_path.stat().st_size > 1000
        and fixed_path.stat().st_mtime >= glb_path.stat().st_mtime
    ):
        return fixed_path

    try:
        scene = trimesh.load(str(glb_path), force="scene", process=False)

        for geometry in scene.geometry.values():
            visual = getattr(geometry, "visual", None)
            material = getattr(visual, "material", None)

            if material is None:
                continue

            if hasattr(material, "metallicFactor"):
                material.metallicFactor = 0.0
                material.roughnessFactor = 0.9
                material.doubleSided = True

            else:
                image = getattr(material, "image", None)

                if image is not None:
                    visual.material = trimesh.visual.material.PBRMaterial(
                        baseColorTexture=image,
                        metallicFactor=0.0,
                        roughnessFactor=0.9,
                        doubleSided=True
                    )

        scene.export(str(fixed_path))

        if fixed_path.exists() and fixed_path.stat().st_size > 1000:
            return fixed_path

    except Exception:
        pass

    return glb_path


def get_texture_images(glb_path):
    """Return the photo texture image(s) stored inside the GLB."""
    images = []

    try:
        scene = trimesh.load(str(glb_path), force="scene", process=False)

        for geometry in scene.geometry.values():
            visual = getattr(geometry, "visual", None)
            material = getattr(visual, "material", None)

            if material is None:
                continue

            image = getattr(material, "baseColorTexture", None)

            if image is None:
                image = getattr(material, "image", None)

            if image is not None:
                images.append(image)

    except Exception:
        pass

    return images


def get_openmvs_result(folder):
    folder = Path(folder)

    return {
        "output_dir": str(folder),
        "dense_cloud": str(folder / "scene_dense.ply"),
        "mesh": str(folder / "scene_dense_mesh_refined.ply"),
        "textured_scene": str(folder / "artifact_textured.glb"),
        "glb_path": str(folder / "artifact_textured.glb")
    }


# =========================================================
# 4. ARCHA OVERVIEW
# =========================================================

# Main navigation is displayed as large, visible choices below the ARCHA masthead.
# A radio selector is used instead of top-edge tabs so the options never get clipped.
st.markdown("""
<div class="main-nav-heading">ARCHA <span>· DIGITAL HERITAGE STUDIO</span></div>
<div class="main-nav-caption">CHOOSE A WORKSPACE</div>
""", unsafe_allow_html=True)
page_choice = st.radio(
    "Choose a workspace",
    ["✦  Overview", "◈  Reconstruction Studio", "⬡  3D Artifact Viewer"],
    horizontal=True,
    label_visibility="collapsed",
    key="archa_main_navigation"
)

if page_choice == "✦  Overview":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">ARCHA · DIGITAL HERITAGE STUDIO</div>
      <div class="hero-title">Bring the past<br>into the present.</div>
      <div class="hero-subtitle">
        Transform overlapping artifact photographs into interactive 3D
        reconstructions. Explore, inspect and digitally preserve cultural heritage
        through photogrammetry and computer vision.
      </div>
      <div class="hero-line"></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">A DIGITAL PRESERVATION WORKSPACE</div>', unsafe_allow_html=True)
    st.title("A new way to preserve history.")
    st.markdown("""
    <div class="section-intro">
      One guided workspace takes you from a set of photographs to a measurable,
      interactive 3D artifact. Open Reconstruction Studio when you are ready to begin.
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="gold-label">CAPTURE  &nbsp; → &nbsp; ALIGN  &nbsp; → &nbsp; RECONSTRUCT  &nbsp; → &nbsp; INSPECT</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="overview-grid">
      <div class="overview-card">
        <div class="overview-index">01 · PHOTOGRAMMETRY</div>
        <div class="overview-heading">Image acquisition</div>
        <p>Upload overlapping photographs of one artifact, captured from multiple viewpoints.</p>
      </div>
      <div class="overview-card">
        <div class="overview-index">02 · COMPUTER VISION</div>
        <div class="overview-heading">Image alignment</div>
        <p>Detect and match visual features, estimate camera positions and build a sparse point cloud.</p>
      </div>
      <div class="overview-card">
        <div class="overview-index">03 · 3D RECONSTRUCTION</div>
        <div class="overview-heading">Geometry & texture</div>
        <p>Generate dense geometry, refine the surface and create a textured 3D model when supported by the source images.</p>
      </div>
      <div class="overview-card">
        <div class="overview-index">04 · DIGITAL PRESERVATION</div>
        <div class="overview-heading">Inspect & measure</div>
        <p>Explore the reconstructed artifact, review its dimensions and examine reconstruction quality.</p>
      </div>
    </div>
    <div class="overview-note">
      <span>THE ARCHA WORKFLOW</span>
      <strong>Photographs → Feature matching → Camera alignment → Point cloud → Mesh → Texture → 3D inspection</strong>
    </div>
    """, unsafe_allow_html=True)

elif page_choice == "◈  Reconstruction Studio":
    st.markdown("""
    <div class="studio-banner">
      <div class="eyebrow">ARCHA · RECONSTRUCTION WORKFLOW</div>
      <div class="studio-banner-title">From photographs to a 3D artifact</div>
      <div class="studio-banner-copy">A guided digital conservation process — capture the object, align its photographs, build its geometry and inspect the reconstructed result.</div>
    </div>
    """, unsafe_allow_html=True)
    capture_tab, align_tab, build_tab, inspect_tab = st.tabs([
        "01  Capture photos",
        "02  Align images",
        "03  Build the model",
        "04  Inspect results"
    ])

    with capture_tab:
        # 5. IMAGE ACQUISITION
        # =========================================================

        st.markdown('<div class="eyebrow">01 / IMAGE ACQUISITION</div>', unsafe_allow_html=True)
        st.header("Artifact Photography Studio")

        st.markdown("""
        <div class="section-intro">
        Begin by uploading overlapping photographs of the same artifact,
        captured from different viewpoints.
        </div>
        """, unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Import artifact photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        # A reconstruction belongs only to the exact upload set that created it.
        # If the uploader is empty on a fresh browser session, or the selected files
        # change, invalidate every previous artifact result before rendering viewers.
        _upload_fingerprint = ""
        if uploaded_files:
            _digest = hashlib.sha256()
            for _file in uploaded_files:
                _digest.update(_file.name.encode("utf-8", errors="ignore"))
                _digest.update(str(getattr(_file, "size", 0)).encode())
                _digest.update(hashlib.sha256(_file.getvalue()).digest())
            _upload_fingerprint = _digest.hexdigest()

        _previous_fingerprint = st.session_state.get("_upload_fingerprint")
        if _previous_fingerprint != _upload_fingerprint:
            _stale_keys = [
                "image_paths", "image_dir", "run_id", "total_uploaded",
                "ply_path", "model_path", "mesh_path", "obj_path",
                "quality_report", "reconstruction_id", "openmvs_result",
                "glb_path", "features_done"
            ]
            for _key in _stale_keys:
                st.session_state.pop(_key, None)
            st.session_state["_upload_fingerprint"] = _upload_fingerprint

        if uploaded_files:
            st.success(f"{len(uploaded_files)} photographs uploaded successfully.")

            if len(uploaded_files) < 20:
                st.warning(
                    "For better reconstruction, use at least 20 overlapping photographs from different angles."
                )

            preview_columns = st.columns(4)

            for i, file in enumerate(uploaded_files[:8]):
                with preview_columns[i % 4]:
                    st.image(
                        file,
                        caption=file.name,
                        use_container_width=True
                    )

            if st.button("Process Artifact Photographs", type="primary"):
                run_id = uuid.uuid4().hex[:10]

                image_dir = DATA_DIR / f"images_{run_id}"
                processed_dir = DATA_DIR / f"processed_{run_id}"

                image_dir.mkdir(parents=True, exist_ok=True)
                processed_dir.mkdir(parents=True, exist_ok=True)

                saved_paths = []
                progress = st.progress(0)

                for i, file in enumerate(uploaded_files):
                    data = np.frombuffer(file.getvalue(), np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

                    if image is None:
                        continue

                    height, width = image.shape[:2]
                    scale = min(1.0, 1400 / max(height, width))

                    if scale < 1:
                        image = cv2.resize(
                            image,
                            (int(width * scale), int(height * scale)),
                            interpolation=cv2.INTER_AREA
                        )

                    safe_name = "".join(
                        c if c.isalnum() or c in "._-" else "_"
                        for c in file.name
                    )

                    image_path = image_dir / f"{i:04d}_{safe_name}"

                    if not cv2.imwrite(str(image_path), image):
                        continue

                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                    cv2.imwrite(
                        str(processed_dir / f"image_{i:04d}.jpg"),
                        gray
                    )

                    saved_paths.append(str(image_path))
                    progress.progress((i + 1) / len(uploaded_files))

                st.session_state["image_paths"] = saved_paths
                st.session_state["image_dir"] = str(image_dir)
                st.session_state["run_id"] = run_id
                st.session_state["total_uploaded"] = len(saved_paths)

                # Clear old reconstruction results so a previous artifact
                # cannot accidentally appear as the newly uploaded artifact.
                for key in [
                    "ply_path",
                    "model_path",
                    "mesh_path",
                    "obj_path",
                    "quality_report",
                    "reconstruction_id",
                    "openmvs_result",
                    "glb_path",
                    "features_done"
                ]:
                    st.session_state.pop(key, None)

                st.success(
                    f"Image preprocessing completed: {len(saved_paths)} photographs."
                )


        # =========================================================

    with align_tab:
        # 6. FEATURE DETECTION AND MATCHING
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">02 / COMPUTER VISION</div>', unsafe_allow_html=True)
        st.header("Feature Detection & Matching")

        st.markdown("""
        <div class="section-intro">
        Detect distinctive image features and identify corresponding points
        between overlapping artifact photographs.
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.get("image_paths"):

            if st.button("Run Feature Detection and Matching"):
                paths = st.session_state["image_paths"]

                orb = cv2.ORB_create(nfeatures=2500)
                results = []
                match_visual = None

                if len(paths) < 2:
                    st.error("At least two images are required.")

                else:
                    for i in range(min(len(paths) - 1, 40)):
                        img1 = cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE)
                        img2 = cv2.imread(paths[i + 1], cv2.IMREAD_GRAYSCALE)

                        if img1 is None or img2 is None:
                            continue

                        kp1, des1 = orb.detectAndCompute(img1, None)
                        kp2, des2 = orb.detectAndCompute(img2, None)

                        good_matches = []

                        if des1 is not None and des2 is not None:
                            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
                            pairs = matcher.knnMatch(des1, des2, k=2)

                            good_matches = [
                                m for pair in pairs if len(pair) == 2
                                for m, n in [pair]
                                if m.distance < 0.75 * n.distance
                            ]

                        results.append({
                            "Image Pair": f"{i + 1} - {i + 2}",
                            "Keypoints Image 1": len(kp1),
                            "Keypoints Image 2": len(kp2),
                            "Good Matches": len(good_matches)
                        })

                        if i == 0:
                            match_visual = cv2.drawMatches(
                                img1,
                                kp1,
                                img2,
                                kp2,
                                good_matches[:80],
                                None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                            )

                    if results:
                        st.dataframe(results, use_container_width=True)

                        if match_visual is not None:
                            st.image(
                                cv2.cvtColor(match_visual, cv2.COLOR_BGR2RGB),
                                caption="ORB Feature Matching Result"
                            )

                        st.session_state["features_done"] = True
                        st.success("Feature detection and matching completed.")


        # =========================================================
        # 7. COLMAP SPARSE RECONSTRUCTION
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">03 / STRUCTURE FROM MOTION</div>', unsafe_allow_html=True)
        st.header("Sparse 3D Reconstruction")

        st.markdown("""
        <div class="section-intro">
        Estimate camera positions and reconstruct the artifact's sparse
        three-dimensional geometry using COLMAP.
        </div>
        """, unsafe_allow_html=True)

        if not colmap:
            st.error("COLMAP was not detected. Check your installation.")

        else:
            st.success("COLMAP detected successfully.")

            if st.session_state.get("image_paths"):

                matching_method = st.selectbox(
                    "COLMAP image matching method",
                    ["Exhaustive Matching", "Sequential Matching"],
                    index=0
                )

                overlap = 10

                if matching_method == "Sequential Matching":
                    overlap = st.slider(
                        "Sequential image overlap",
                        5, 30, 15, 5
                    )

                if matching_method == "Exhaustive Matching":
                    st.caption(
                        "Exhaustive matching is useful when image order does not follow the camera rotation sequence."
                    )

                if st.button("Generate Sparse 3D Point Cloud", type="primary"):

                    image_dir = Path(st.session_state["image_dir"])
                    reconstruction_id = uuid.uuid4().hex[:10]

                    database = OUTPUT_DIR / f"database_{reconstruction_id}.db"
                    sparse_dir = OUTPUT_DIR / f"sparse_{reconstruction_id}"

                    sparse_dir.mkdir(parents=True, exist_ok=True)

                    process_env = os.environ.copy()

                    if QT_PLUGINS.exists():
                        process_env["QT_PLUGIN_PATH"] = str(QT_PLUGINS)

                    if QT_PLATFORMS.exists():
                        process_env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(QT_PLATFORMS)

                    commands = [
                        ("Extracting SIFT features", [
                            colmap,
                            "feature_extractor",
                            "--database_path", str(database),
                            "--image_path", str(image_dir),
                            "--ImageReader.single_camera", "1"
                        ])
                    ]

                    if matching_method == "Exhaustive Matching":
                        commands.append((
                            "Matching all image pairs",
                            [
                                colmap,
                                "exhaustive_matcher",
                                "--database_path", str(database)
                            ]
                        ))

                    else:
                        commands.append((
                            "Matching overlapping photographs",
                            [
                                colmap,
                                "sequential_matcher",
                                "--database_path", str(database),
                                "--SequentialMatching.overlap", str(overlap)
                            ]
                        ))

                    commands.append((
                        "Estimating camera positions and 3D points",
                        [
                            colmap,
                            "mapper",
                            "--database_path", str(database),
                            "--image_path", str(image_dir),
                            "--output_path", str(sparse_dir)
                        ]
                    ))

                    try:
                        for label, command in commands:
                            with st.spinner(label + "..."):
                                result = subprocess.run(
                                    command,
                                    capture_output=True,
                                    text=True,
                                    timeout=3600,
                                    env=process_env,
                                    cwd=str(BASE)
                                )

                            if result.returncode != 0:
                                st.error(label + " failed.")
                                st.code(
                                    (result.stderr or result.stdout or "")[-4000:]
                                )
                                st.stop()

                        models = [
                            p for p in sparse_dir.iterdir()
                            if p.is_dir()
                            and (p / "images.bin").exists()
                            and (p / "points3D.bin").exists()
                        ]

                        if not models:
                            st.error(
                                "COLMAP could not create a valid sparse model. Check image overlap and feature matching."
                            )
                            st.stop()

                        best_model = None
                        best_count = -1

                        for candidate in models:
                            try:
                                candidate_report = analyze_colmap_model(candidate)

                                if candidate_report["registered_images"] > best_count:
                                    best_count = candidate_report["registered_images"]
                                    best_model = candidate

                            except Exception:
                                continue

                        if best_model is None:
                            st.error("No valid COLMAP reconstruction model was found.")
                            st.stop()

                        ply_path = OUTPUT_DIR / f"artifact_point_cloud_{reconstruction_id}.ply"

                        conversion = subprocess.run(
                            [
                                colmap,
                                "model_converter",
                                "--input_path", str(best_model),
                                "--output_path", str(ply_path),
                                "--output_type", "PLY"
                            ],
                            capture_output=True,
                            text=True,
                            timeout=300,
                            env=process_env,
                            cwd=str(BASE)
                        )

                        if conversion.returncode != 0:
                            st.error("Point cloud conversion failed.")
                            st.code(
                                (conversion.stderr or conversion.stdout or "")[-3000:]
                            )
                            st.stop()

                        st.session_state["ply_path"] = str(ply_path)
                        st.session_state["model_path"] = str(best_model)
                        st.session_state["reconstruction_id"] = reconstruction_id

                        st.success(
                            f"Sparse reconstruction completed using {matching_method}!"
                        )

                        st.info(
                            f"Registered images: {best_count} / {st.session_state.get('total_uploaded', 0)}"
                        )

                    except subprocess.TimeoutExpired:
                        st.error(
                            "Reconstruction timed out. Try fewer images or use Sequential Matching."
                        )

                    except Exception as error:
                        st.error(f"COLMAP error: {error}")


        # =========================================================

    with build_tab:
        # 8. SPARSE POINT CLOUD VIEWER
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">04 / SPATIAL VISUALIZATION</div>', unsafe_allow_html=True)
        st.header("Interactive Point Cloud Laboratory")

        ply_path = st.session_state.get("ply_path")

        if ply_path and Path(ply_path).exists():

            try:
                cloud = trimesh.load(ply_path, process=False)
                points = np.asarray(cloud.vertices)

                if len(points) > 0:
                    step = max(1, len(points) // 15000)
                    points = points[::step]

                    fig = go.Figure(
                        data=[
                            go.Scatter3d(
                                x=points[:, 0],
                                y=points[:, 1],
                                z=points[:, 2],
                                mode="markers",
                                marker=dict(
                                    size=2,
                                    color="#b85f3d",
                                    opacity=0.85
                                )
                            )
                        ]
                    )

                    fig.update_layout(
                        title="Sparse 3D Artifact Point Cloud",
                        paper_bgcolor="#ffffff",
                        plot_bgcolor="#ffffff",
                        font=dict(color="#245b50"),
                        scene=dict(
                            aspectmode="data",
                            bgcolor="#ffffff",
                            xaxis=dict(
                                backgroundcolor="#f3f1eb",
                                gridcolor="#d9ded7",
                                color="#58645e"
                            ),
                            yaxis=dict(
                                backgroundcolor="#f3f1eb",
                                gridcolor="#d9ded7",
                                color="#58645e"
                            ),
                            zaxis=dict(
                                backgroundcolor="#f3f1eb",
                                gridcolor="#d9ded7",
                                color="#58645e"
                            )
                        ),
                        height=650,
                        margin=dict(l=0, r=0, t=45, b=0)
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.metric("Displayed 3D Points", f"{len(points):,}")

            except Exception as error:
                st.error(f"Point cloud viewer error: {error}")

        else:
            st.info("Your point cloud will appear here after reconstruction.")


        # =========================================================
        # 9. EXPERIMENTAL SURFACE RECONSTRUCTION
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">05 / SURFACE RECONSTRUCTION</div>', unsafe_allow_html=True)
        st.header("3D Artifact Surface Laboratory")

        st.markdown("""
        <div class="section-intro">
        Generate an experimental triangular surface mesh from the sparse
        point cloud using Open3D Poisson reconstruction.
        This is an approximate surface reconstruction, not dense MVS.
        </div>
        """, unsafe_allow_html=True)

        if not ply_path or not Path(ply_path).exists():

            st.info("Generate a sparse point cloud before creating a mesh.")

        else:

            if st.button("Generate 3D Artifact Mesh", type="primary"):

                try:
                    import open3d as o3d

                    with st.spinner("Preparing reconstructed point cloud..."):

                        source_cloud = o3d.io.read_point_cloud(ply_path)

                        if len(source_cloud.points) < 50:
                            st.error("Not enough points for mesh generation.")
                            st.stop()

                        source_cloud, _ = source_cloud.remove_statistical_outlier(
                            nb_neighbors=15,
                            std_ratio=2.0
                        )

                        source_cloud = source_cloud.voxel_down_sample(
                            voxel_size=0.005
                        )

                        source_cloud.estimate_normals(
                            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                                radius=0.05,
                                max_nn=30
                            )
                        )

                        source_cloud.orient_normals_consistent_tangent_plane(20)

                    with st.spinner("Generating approximate artifact surface..."):

                        mesh, densities = (
                            o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                                source_cloud,
                                depth=7
                            )
                        )

                        densities = np.asarray(densities)
                        threshold = np.quantile(densities, 0.02)

                        mesh.remove_vertices_by_mask(densities < threshold)
                        mesh = mesh.crop(
                            source_cloud.get_axis_aligned_bounding_box()
                        )

                        mesh.remove_degenerate_triangles()
                        mesh.remove_duplicated_vertices()
                        mesh.remove_duplicated_triangles()
                        mesh.remove_non_manifold_edges()
                        mesh.compute_vertex_normals()

                    if len(mesh.triangles) == 0:
                        st.error(
                            "No usable surface was generated. The sparse point cloud may be too thin."
                        )
                        st.stop()

                    mesh_path = OUTPUT_DIR / "artifact_mesh.ply"
                    obj_path = OUTPUT_DIR / "artifact_mesh.obj"

                    ply_written = o3d.io.write_triangle_mesh(str(mesh_path), mesh)
                    obj_written = o3d.io.write_triangle_mesh(str(obj_path), mesh)

                    if not ply_written or not mesh_path.exists() or mesh_path.stat().st_size < 100:
                        raise RuntimeError("Open3D could not save a valid PLY mesh file.")

                    st.session_state["mesh_path"] = str(mesh_path)
                    st.session_state["obj_path"] = str(obj_path) if obj_written else None

                    st.success("Approximate 3D artifact mesh generated successfully!")

                except ImportError:
                    st.error(
                        "Open3D is missing. Install it using 'python -m pip install open3d'."
                    )

                except Exception as error:
                    st.error(f"Mesh generation failed: {error}")

            # Keep the preview visible on later Streamlit reruns, not only
            # during the button-click event that created the mesh.
            saved_mesh_path = st.session_state.get("mesh_path")
            if saved_mesh_path and Path(saved_mesh_path).exists():
                st.subheader("Generated Artifact Mesh Preview")
                try:
                    render_approximate_mesh_preview(
                        saved_mesh_path,
                        chart_key=f"archa_mesh_preview_{st.session_state.get('reconstruction_id', 'current')}"
                    )
                except Exception as preview_error:
                    st.error(f"The mesh was saved, but its preview could not be rendered: {preview_error}")

        # 11. DENSE TEXTURED RECONSTRUCTION - OPENMVS
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">07 / DENSE RECONSTRUCTION</div>', unsafe_allow_html=True)
        st.header("Textured 3D Artifact Reconstruction")

        st.markdown("""
        <div class="section-intro">
        Create a detailed, realistic digital artifact using dense photogrammetry,
        mesh refinement and texture mapping. Your final textured model will appear
        in the interactive exhibition below.
        </div>
        """, unsafe_allow_html=True)


        # Determine whether the user is working on a new upload.
        # If a new upload exists but COLMAP has not yet run, do not show
        # an older artifact from a previous reconstruction.

        has_current_upload = bool(st.session_state.get("image_dir"))
        current_reconstruction_id = st.session_state.get("reconstruction_id")

        selected_folder = None

        if current_reconstruction_id:
            expected_folder = OUTPUT_DIR / f"openmvs_{current_reconstruction_id}"

            if expected_folder.exists():
                selected_folder = expected_folder

        # Deliberately do not auto-load the latest folder from outputs/.
        # A viewer is populated only by the current session's reconstruction.


        # If a valid GLB already exists, reuse it immediately.
        if selected_folder:

            existing_glb = selected_folder / "artifact_textured.glb"

            # Repair a previously exported GLB in-place when it references
            # texture files externally. This avoids rerunning dense reconstruction.
            if existing_glb.exists() and existing_glb.stat().st_size > 1000:
                try:
                    embed_glb_image_textures(existing_glb)
                except Exception as texture_pack_error:
                    st.warning(
                        f"Existing GLB texture packaging needs regeneration: {texture_pack_error}"
                    )

            if (
                existing_glb.exists()
                and existing_glb.stat().st_size > 1000
                and glb_has_embedded_basecolor_texture(existing_glb)
            ):

                st.session_state["openmvs_result"] = get_openmvs_result(
                    selected_folder
                )
                st.session_state["glb_path"] = str(existing_glb)

                st.success("Your existing textured 3D reconstruction is ready.")

            else:
                st.info(
                    "Preparing the textured model will resume any missing OpenMVS stages in this reconstruction, then export the interactive GLB. Existing completed stages are reused."
                )

                if st.button(
                    "Prepare Interactive 3D Artifact",
                    type="primary",
                    use_container_width=True
                ):
                    try:
                        with st.spinner(
                            "Checking existing OpenMVS files and resuming only missing reconstruction stages..."
                        ):
                            glb_file = export_glb_from_existing_openmvs(
                                selected_folder
                            )

                        st.session_state["openmvs_result"] = get_openmvs_result(
                            selected_folder
                        )
                        st.session_state["glb_path"] = str(glb_file)

                        st.success("Your interactive 3D artifact is ready.")
                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Could not prepare the interactive model: {error}"
                        )


        # If the current reconstruction has not been processed by OpenMVS,
        # run the pipeline only when the required COLMAP model is available.
        elif (
            st.session_state.get("image_dir")
            and st.session_state.get("model_path")
            and current_reconstruction_id
        ):

            st.success("Your current artifact photographs and COLMAP reconstruction are ready.")

            if st.button(
                "Generate Realistic Textured 3D Model",
                type="primary",
                use_container_width=True
            ):

                try:
                    with st.spinner(
                        "OpenMVS is generating the dense textured model. This may take several minutes..."
                    ):

                        openmvs_result = run_openmvs_pipeline(
                            image_folder=st.session_state["image_dir"],
                            model_folder=st.session_state["model_path"],
                            reconstruction_id=current_reconstruction_id
                        )

                        st.session_state["openmvs_result"] = openmvs_result
                        st.session_state["glb_path"] = openmvs_result["glb_path"]

                    st.success("Your realistic textured 3D artifact is ready.")
                    st.rerun()

                except Exception as error:
                    st.error("OpenMVS reconstruction failed.")
                    st.error(str(error))


        elif has_current_upload and not current_reconstruction_id:

            st.info(
                "Your photographs are processed. Complete the COLMAP sparse reconstruction above before generating the detailed textured model."
            )

        else:

            st.info(
                "Upload and process artifact photographs, then generate a COLMAP reconstruction to begin."
            )

        # ---- Rebuild a saved reconstruction at higher quality ----
        st.divider()

        with st.expander("Rebuild a saved reconstruction at higher quality (advanced)"):

            saved_folders = list_saved_openmvs_folders()

            if not saved_folders:
                st.info("No saved OpenMVS reconstruction was found in the outputs folder.")

            else:
                st.caption(
                    "Runs dense reconstruction, mesh refinement and photo texturing "
                    "again with improved settings, using a reconstruction that was "
                    "already saved. You do not need to upload photographs or run "
                    "COLMAP again. This takes several minutes."
                )

                chosen_name = st.selectbox(
                    "Saved reconstruction (newest first)",
                    [folder.name for folder in saved_folders],
                    key="rebuild_folder_choice"
                )

                rebuild_quality = st.selectbox(
                    "Rebuild quality",
                    [
                        "Full resolution (best quality)",
                        "Half resolution (faster)"
                    ],
                    key="rebuild_quality_choice"
                )

                if st.button("Rebuild Textured 3D Model", key="rebuild_model_button"):

                    chosen_folder = OUTPUT_DIR / chosen_name

                    try:
                        with st.spinner(
                            "Rebuilding the textured model. Please keep this window open..."
                        ):
                            rebuilt_glb = run_openmvs_dense_stages(
                                chosen_folder,
                                get_process_env(),
                                0 if rebuild_quality.startswith("Full") else 1
                            )

                        st.session_state["openmvs_result"] = get_openmvs_result(
                            chosen_folder
                        )
                        st.session_state["glb_path"] = str(rebuilt_glb)

                        st.success(
                            "The textured model was rebuilt. Open the 3D Artifact Viewer workspace to see it."
                        )

                    except Exception as rebuild_error:
                        st.error("Rebuild failed.")
                        st.code(str(rebuild_error))

    with inspect_tab:
        # 13. PRELIMINARY SURFACE ANALYSIS
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">09 / SURFACE STUDY</div>', unsafe_allow_html=True)
        st.header("Preliminary Surface Analysis")

        st.markdown("""
        <div class="section-intro">
        Screen artifact photographs for fine edges and surface irregularities.
        Candidate regions are highlighted for closer archaeological inspection.
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.get("image_paths"):

            if st.button("Analyze Surface Edges"):

                image = cv2.imread(
                    st.session_state["image_paths"][0]
                )

                if image is not None:

                    gray = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2GRAY
                    )

                    # Contrast-limited enhancement helps reveal faint surface boundaries.
                    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
                    smoothed = cv2.bilateralFilter(enhanced, 7, 45, 45)
                    edges = cv2.Canny(smoothed, 45, 130)
                    edges = cv2.morphologyEx(
                        edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
                    )

                    overlay = image.copy()
                    overlay[edges > 0] = (25, 35, 240)

                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                            caption="Original Artifact Photograph",
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                            caption="Candidate edges / irregularities highlighted in red",
                            use_container_width=True
                        )

                    st.image(
                        edges,
                        caption="Canny Edge Map",
                        use_container_width=True
                    )

                    st.caption(
                        "Red highlights mark image edges that may include cracks, object boundaries, texture or shadows. "
                        "This is preliminary 2D screening, not confirmed crack detection. Compare with the 3D surface map; "
                        "photograph-only edges are not automatically projected onto the 3D model."
                    )

                else:
                    st.error("Unable to read the selected image.")

        else:

            st.info(
                "Upload artifact photographs to perform preliminary surface analysis."
            )


        # =========================================================
        # 14. RECONSTRUCTION QUALITY REPORT
        # =========================================================

        st.divider()
        st.markdown('<div class="eyebrow">10 / RESEARCH ANALYTICS</div>', unsafe_allow_html=True)
        st.header("Reconstruction Quality Report")

        model_path = st.session_state.get("model_path")

        if not model_path and st.session_state.get("reconstruction_id"):

            reconstruction_id = st.session_state["reconstruction_id"]
            sparse_dir = OUTPUT_DIR / f"sparse_{reconstruction_id}"

            if sparse_dir.exists():

                models = [
                    p for p in sparse_dir.iterdir()
                    if p.is_dir()
                    and (p / "images.bin").exists()
                    and (p / "points3D.bin").exists()
                ]

                if models:

                    best_model = None
                    best_count = -1

                    for candidate in models:
                        try:
                            candidate_report = analyze_colmap_model(
                                candidate
                            )

                            if candidate_report["registered_images"] > best_count:
                                best_count = candidate_report["registered_images"]
                                best_model = candidate

                        except Exception:
                            continue

                    if best_model:
                        model_path = str(best_model)


        if model_path and Path(model_path).exists():

            try:
                report = analyze_colmap_model(model_path)

                total_images = st.session_state.get(
                    "total_uploaded",
                    len(st.session_state.get("image_paths", []))
                )

                registered = report["registered_images"]

                ratio = (
                    registered / total_images * 100
                    if total_images else 0
                )

                st.subheader("Reconstruction Statistics")

                col1, col2, col3 = st.columns(3)

                col1.metric("Uploaded Images", total_images)
                col2.metric("Registered Images", registered)
                col3.metric("Registration Ratio", f"{ratio:.1f}%")

                st.divider()

                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "Reconstructed 3D Points",
                    f"{report['total_3d_points']:,}"
                )

                col5.metric(
                    "Average Track Length",
                    f"{report['average_track_length']:.2f}"
                )

                col6.metric(
                    "Mean Reprojection Error",
                    f"{report['mean_reprojection_error']:.4f} px"
                )

                st.subheader("Reconstruction Assessment")

                if ratio >= 80:

                    st.success(
                        "High image registration coverage. Most uploaded images were registered."
                    )

                elif ratio >= 50:

                    st.warning(
                        "Moderate image registration coverage. Some images were not registered."
                    )

                else:

                    st.warning(
                        "Low image registration coverage. Image overlap and matching quality may need improvement."
                    )

                st.caption(
                    "Registration coverage measures the proportion of uploaded images "
                    "registered by COLMAP. Track length indicates how many image "
                    "observations support each 3D point on average. Reprojection error "
                    "measures average image-space discrepancy. These metrics do not "
                    "alone guarantee geometric accuracy."
                )

                st.session_state["quality_report"] = report

            except Exception as error:
                st.error(
                    f"Unable to generate reconstruction report: {error}"
                )

        else:

            st.info(
                "Generate a sparse 3D point cloud to view reconstruction statistics."
            )


elif page_choice == "⬡  3D Artifact Viewer":
    # =========================================================
    # 10. INTERACTIVE MESH VIEWER
    # =========================================================

    st.divider()
    st.markdown('<div class="eyebrow">06 / DIGITAL ARTIFACT EXHIBITION</div>', unsafe_allow_html=True)
    st.header("Interactive 3D Artifact Viewer")

    st.markdown("""
    <div class="section-intro">
    Explore the reconstructed artifact in three dimensions.
    Use your mouse to rotate, zoom and pan around the model.
    </div>
    """, unsafe_allow_html=True)

    mesh_path = st.session_state.get("mesh_path")

    if mesh_path and Path(mesh_path).exists():
        try:
            render_approximate_mesh_preview(mesh_path, chart_key="archa_mesh_viewer")
        except Exception as error:
            st.error(f"Mesh viewer error: {error}")
    else:
        st.info("Generate an approximate mesh in Reconstruction Studio → Build the model to explore it here.")



    # =========================================================
    # 12. IMMERSIVE TEXTURED GLB VIEWER + DIMENSIONS
    # =========================================================

    st.divider()
    st.markdown('<div class="eyebrow">08 / TEXTURED DIGITAL EXHIBITION</div>', unsafe_allow_html=True)
    st.header("Immersive Textured Artifact Viewer")

    st.markdown("""
    <div class="section-intro">
    Examine the actual textured OpenMVS reconstruction.
    Rotate, zoom and explore the artifact from every angle
    without physically handling the original object.
    </div>
    """, unsafe_allow_html=True)

    glb_path = st.session_state.get("glb_path")

    if not glb_path and st.session_state.get("openmvs_result"):
        glb_path = st.session_state["openmvs_result"].get("glb_path")


    if glb_path and Path(glb_path).exists():

        try:
            # Actual textured GLB viewer
            render_glb_viewer(glb_path)

            with st.expander("Texture map used by the model (diagnostic)"):
                atlas_images = get_texture_images(glb_path)

                if atlas_images:
                    for atlas_index, atlas in enumerate(atlas_images):
                        try:
                            preview = atlas.convert("RGB")
                            original_size = preview.size
                            preview.thumbnail((1024, 1024))

                            st.image(
                                preview,
                                caption=(
                                    f"Texture atlas {atlas_index + 1} "
                                    f"({original_size[0]} x {original_size[1]} px)"
                                ),
                                use_container_width=True
                            )
                        except Exception:
                            st.info("A texture image was found but could not be previewed.")
                else:
                    st.info("No texture image was found inside the model.")

            render_measurement_panel(glb_path, key_suffix="textured")

        except Exception as error:
            st.error(
                f"Textured model viewer or measurement error: {error}"
            )

    else:
        st.info(
            "Your actual textured 3D artifact will appear here after OpenMVS reconstruction and texture mapping."
        )
        approximate_path = st.session_state.get("mesh_path")
        if approximate_path and Path(approximate_path).exists():
            try:
                st.divider()
                render_measurement_panel(approximate_path, key_suffix="approximate")
            except Exception as measurement_error:
                st.warning(f"Could not calculate approximate mesh measurements: {measurement_error}")

    # 3D geometric inspection map: use the textured model when available, otherwise the approximate mesh.
    surface_model_path = None
    if glb_path and Path(glb_path).exists():
        surface_model_path = glb_path
    else:
        approximate_path = st.session_state.get("mesh_path")
        if approximate_path and Path(approximate_path).exists():
            surface_model_path = approximate_path

    st.divider()
    st.markdown('<div class="eyebrow">09 / DAMAGE & SURFACE INSPECTION</div>', unsafe_allow_html=True)
    st.header("3D Damage & Crack Inspection")
    st.markdown(
        "The model is examined for sharp geometric discontinuities and abrupt surface transitions. "
        "Potential regions are highlighted directly on an interactive 3D mesh for closer review."
    )
    if surface_model_path:
        try:
            render_3d_surface_anomaly_map(surface_model_path, chart_key="archa_damage_surface_map")
        except Exception as damage_error:
            st.warning(f"3D surface inspection could not be generated: {damage_error}")
    else:
        st.info("Generate an approximate mesh or a textured OpenMVS model to view the 3D surface inspection map.")

    st.caption(
        "Research limitation: image-edge and mesh-discontinuity analysis are preliminary screening methods. "
        "They can highlight texture, shadows, reconstruction noise and natural edges as well as possible damage. "
        "They do not establish crack depth, age, cause or conservation status."
    )


# =========================================================
# 15. PREMIUM FOOTER
# =========================================================

st.markdown("""
<div class="footer">
  <div class="footer-title">ARCHA</div>
  <div class="gold-label">3D HERITAGE RECONSTRUCTION STUDIO</div>
  <div class="footer-text">
    3D Artifact Reconstruction Using Photogrammetry<br>
    Computer Vision · Structure from Motion · 3D Visualization<br>
    Preserving cultural heritage through digital innovation
  </div>
</div>
""", unsafe_allow_html=True)