# -*- coding: utf-8 -*-
"""SKAB 발표용 그림 11개: PPT 다크 네이비 테마, PNG/SVG + 미리보기.

필요 패키지: pip install numpy pandas matplotlib pillow
실행: python skab_ppt_figures_dark.py
"""
from pathlib import Path
import os
import math
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

# 평소에는 아래 Windows 경로를 사용. 테스트 환경에서는 SKAB_ROOT로 덮어쓸 수 있음.
ROOT = Path(os.environ.get('SKAB_ROOT',
    r'C:\Users\CENOTech\PycharmProjects\PythonProject28\data\SKAB-master'))
DATA = ROOT / 'data'
S2 = ROOT / 'skab_step2_results'
S4 = ROOT / 'skab_step4_results'
S5 = ROOT / 'skab_step5_results'
S6 = ROOT / 'skab_step6_results'
S7 = ROOT / 'skab_step7_final_test'
S8 = ROOT / 'skab_step8_analysis'
OUT = ROOT / 'skab_ppt_figures_dark'
OUT.mkdir(parents=True, exist_ok=True)

# 사용자 PPT에 맞춘 색상: 거의 검정인 남색 + 남청색 패널
BG = '#050A12'
PANEL = '#102536'
PANEL_2 = '#162F43'
BORDER = '#2A5068'
GRID = '#406179'
TEXT = '#EDF4FB'
MUTED = '#B8C8D8'
CYAN = '#16B9F2'
TEAL = '#1CC6B4'
BLUE = '#548CF4'
ORANGE = '#F5A94F'
RED = '#FF3B47'
PINK = '#EE4B88'
WHITE = '#FFFFFF'
CREATED = []

# Windows에서는 Malgun Gothic을 우선 사용
available = {f.name for f in font_manager.fontManager.ttflist}
for name in ('Malgun Gothic', 'NanumGothic', 'AppleGothic', 'DejaVu Sans'):
    if name in available:
        plt.rcParams['font.family'] = name
        break
plt.rcParams.update({
    'axes.unicode_minus': False,
    'figure.facecolor': BG, 'axes.facecolor': PANEL,
    'savefig.facecolor': BG, 'savefig.edgecolor': BG,
    'axes.edgecolor': BORDER, 'axes.labelcolor': TEXT,
    'text.color': TEXT, 'axes.titlecolor': TEXT,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'grid.color': GRID, 'grid.alpha': .30,
    'font.size': 12, 'axes.labelsize': 12,
    'axes.titlesize': 18, 'axes.titleweight': 'bold',
    'svg.fonttype': 'none',
})


def load_csv(path, columns=None):
    if not path.is_file():
        raise FileNotFoundError(f'결과 파일을 찾을 수 없습니다: {path}')
    df = pd.read_csv(path, encoding='utf-8-sig')
    missing = set(columns or []) - set(df.columns)
    if missing:
        raise ValueError(f'{path.name}에 필요한 열이 없습니다: {sorted(missing)}')
    return df


def make_ax(figsize=(10, 5.3)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    return fig, ax


def style(ax, title, subtitle='', ylabel='', xlabel='', axis='y'):
    ax.set_title(title, fontsize=20, loc='left', pad=29 if subtitle else 17, color=TEXT)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes,
                ha='left', va='bottom', color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, labelpad=10)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=9)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(axis=axis, color=GRID, alpha=.24)
    ax.set_axisbelow(True)


def legend(ax, **kwargs):
    l = ax.legend(frameon=True, facecolor=PANEL_2, edgecolor=BORDER,
                  labelcolor=TEXT, fontsize=10, **kwargs)
    for t in l.get_texts():
        t.set_color(TEXT)


def annotate_bars(ax, bars, suffix='', decimals=3, dy=4):
    for b in bars:
        v = float(b.get_height())
        ax.annotate(f'{v:.{decimals}f}{suffix}',
                    (b.get_x() + b.get_width()/2, v),
                    xytext=(0, dy), textcoords='offset points',
                    ha='center', va='bottom', color=TEXT,
                    fontsize=10, weight='bold', clip_on=False)


def save(fig, name, label):
    fig.savefig(OUT / f'{name}.png', dpi=240, bbox_inches='tight',
                facecolor=BG, pad_inches=.24)
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight',
                facecolor=BG, pad_inches=.24)
    plt.close(fig)
    CREATED.append((name, label))
    print(f'[완료] {name}.png / {name}.svg', flush=True)


def find_sensor_shift():
    preferred = S4 / '08_sensor_shift_summary.csv'
    candidates = [preferred] + sorted(S4.glob('*.csv'))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path, encoding='utf-8-sig')
            if {'sensor', 'median_abs_standardized_shift'}.issubset(df.columns):
                return df
        except (OSError, pd.errors.ParserError, UnicodeError):
            pass
    # 코드에 표시된 수치는 Step 4 실행 로그의 실제 값. 임의 수치 아님.
    print('[참고] Step4 센서 요약 CSV를 찾지 못하여 Step4 콘솔 로그의 수치를 사용합니다.')
    return pd.DataFrame({
        'sensor': ['Volume Flow RateRMS', 'Temperature', 'Thermocouple',
                   'Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure', 'Voltage'],
        'median_abs_standardized_shift': [2.370084, .858754, .714434,
                                           .366550, .333916, .118211, .067675, .032968],
    })


def fig01_dataset(manifest):
    total = int(manifest.rows.sum())
    anomal = int(manifest.anomaly_rows.sum())
    normal = total - anomal
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 6.7),
                                      gridspec_kw={'width_ratios': [1.1, 1]})
    fig.patch.set_facecolor(BG)
    left.set_facecolor(BG)
    right.set_facecolor(BG)
    left.axis('off')
    left.text(.02, .90, 'SKAB 데이터 구성', size=23, color=TEXT,
              weight='bold', transform=left.transAxes)
    info = [('전체 관측값', f'{total:,}'), ('실험 CSV', f'{len(manifest)}'),
            ('정상 시점', f'{normal:,}'), ('이상 시점', f'{anomal:,}'),
            ('이상 비율', f'{100*anomal/total:.2f}%')]
    for i,(label,value) in enumerate(info):
        y = .76 - i * .13
        left.text(.04, y, label, color=MUTED, size=14, transform=left.transAxes)
        left.text(.88, y, value, ha='right', color=CYAN if i<2 else (RED if i==4 else TEXT),
                  size=20, weight='bold', transform=left.transAxes)
        left.plot([.04,.90], [y-.055,y-.055], color=BORDER, lw=1,
                  transform=left.transAxes, clip_on=False)
    right.pie([normal, anomal], startangle=90, colors=[BLUE, ORANGE],
              wedgeprops={'width': .36, 'edgecolor': BG, 'linewidth': 2},
              autopct='%1.2f%%', pctdistance=.81,
              textprops={'color': TEXT, 'fontsize': 12, 'weight': 'bold'})
    right.text(0, .08, '총 관측값', ha='center', color=MUTED, size=13)
    right.text(0, -.12, f'{total:,}', ha='center', color=TEXT, size=23, weight='bold')
    right.legend(handles=[Patch(color=BLUE, label='정상'), Patch(color=ORANGE, label='이상')],
                 loc='lower center', bbox_to_anchor=(.5,-.13), ncol=2,
                 facecolor=PANEL_2, edgecolor=BORDER, labelcolor=TEXT)
    fig.subplots_adjust(left=.05,right=.95,top=.92,bottom=.12,wspace=.08)
    save(fig, '01_dataset_distribution_dark', '데이터 분포')


def fig02_sensor_shift():
    df = find_sensor_shift().sort_values('median_abs_standardized_shift', ascending=True)
    names = {'Volume Flow RateRMS':'유량','Temperature':'모터 온도','Thermocouple':'유체 온도',
             'Accelerometer1RMS':'진동 1','Accelerometer2RMS':'진동 2',
             'Current':'전류','Pressure':'압력','Voltage':'전압'}
    labels = [names.get(x,x) for x in df.sensor]
    values = df.median_abs_standardized_shift.to_numpy(dtype=float)
    colors = [TEAL if n in {'유량','모터 온도','유체 온도'} else '#718DA2' for n in labels]
    fig, ax = make_ax((11.5, 6.1))
    bars = ax.barh(labels, values, color=colors, height=.62)
    ax.set_xlim(0, max(values)*1.20)
    for b,v in zip(bars,values):
        ax.text(v + max(values)*.025, b.get_y()+b.get_height()/2,
                f'{v:.3f}', va='center', color=TEXT, fontsize=11)
    style(ax,'센서별 정상·이상 차이','Validation 실험 · 파일별 표준화 평균 차이의 절댓값 중앙값',
          xlabel='표준화 차이 지표', axis='x')
    fig.tight_layout(pad=2.5)
    save(fig, '02_sensor_shift_dark', '센서별 차이')


def fig03_real_timeseries(manifest):
    val = manifest[manifest.split=='validation']
    preferred = val[val.file.astype(str).str.replace('\\','/',regex=False)=='other/1.csv']
    candidates = pd.concat([preferred,val]).drop_duplicates('file')
    chosen = None
    for row in candidates.itertuples(index=False):
        path = DATA / str(row.file).replace('\\','/')
        if not path.exists():
            continue
        df = pd.read_csv(path, sep=';')
        if ('anomaly' in df.columns and df['anomaly'].astype(int).sum()>0 and
            {'Volume Flow RateRMS','Temperature','Thermocouple'}.issubset(df.columns)):
            chosen = (str(row.file), df)
            break
    if chosen is None:
        raise RuntimeError('이상이 포함된 Validation CSV를 찾지 못했습니다.')
    filename, df = chosen
    y = df.anomaly.astype(int).to_numpy()
    edges = np.diff(np.r_[0,y,0]); begins = np.where(edges==1)[0]; ends = np.where(edges==-1)[0]
    fig,axs = plt.subplots(3,1,figsize=(12.6,7.0),sharex=True)
    fig.patch.set_facecolor(BG)
    cols = [('Volume Flow RateRMS','유량',CYAN),('Temperature','모터 온도',TEAL),
            ('Thermocouple','유체 온도',ORANGE)]
    xx = np.arange(len(df))
    for ax,(col,label,color) in zip(axs,cols):
        ax.set_facecolor(PANEL)
        ax.plot(xx,df[col].to_numpy(float),color=color,lw=1.75)
        for a,b in zip(begins,ends):
            ax.axvspan(a,b,color=RED,alpha=.18)
            ax.axvline(a,color=PINK,ls='--',lw=1.1,alpha=.8)
        ax.set_ylabel(label,color=TEXT)
        ax.grid(alpha=.18,color=GRID)
        ax.tick_params(colors=MUTED)
        for s in ax.spines.values(): s.set_color(BORDER)
    axs[0].set_title(f'이상 발생 전후 센서 변화 — {filename}',fontsize=20,
                     loc='left',pad=18,color=TEXT,weight='bold')
    axs[0].legend(handles=[Patch(facecolor=RED,alpha=.35,label='실제 이상 구간')],
                  facecolor=PANEL_2,edgecolor=BORDER,labelcolor=TEXT,loc='upper right')
    axs[-1].set_xlabel('파일 내 시점 인덱스',color=MUTED)
    fig.tight_layout(pad=2.1,h_pad=1)
    save(fig,'03_validation_sensor_timeseries_dark','실제 센서 시계열')


def fig04_protocol(manifest):
    counts = manifest.groupby('split').file.nunique().to_dict()
    fig, ax = plt.subplots(figsize=(12.8,6.9))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.axis('off'); ax.set_xlim(0,13); ax.set_ylim(0,7)
    ax.text(.35,6.65,'모델 비교 및 평가 프로토콜',color=TEXT,size=22,weight='bold')
    def box(x,y,w,h,title,sub,fill=PANEL):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12,rounding_size=.20',
                      lw=1,edgecolor=BORDER,facecolor=fill))
        ax.text(x+w/2,y+h*.64,title,ha='center',va='center',fontsize=15,weight='bold',color=TEXT)
        ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=10,color=MUTED)
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=17,
                        color=CYAN,lw=1.8))
    box(.35,4.95,3.5,1.08,f"Train · {counts.get('train',0)}개 파일",'정상 시점만 학습')
    box(4.72,4.95,3.5,1.08,f"Validation · {counts.get('validation',0)}개",'모델·임계값 선택')
    box(9.08,4.95,3.5,1.08,f"Test · {counts.get('test',0)}개",'최종 평가만 수행')
    arrow(3.94,5.49,4.60,5.49); arrow(8.31,5.49,8.96,5.49)
    ax.text(6.5,4.45,'파일 단위 분할 · Test에서 재학습 및 임계값 조정 없음',
            ha='center',size=11,color=MUTED)
    box(1.0,2.4,4.65,1.26,'Isolation Forest','전체 8센서 · 분리 기반 이상 점수',PANEL_2)
    box(7.35,2.4,4.65,1.26,'Autoencoder','최종 3센서 · 재구성 오차 기반',PANEL_2)
    arrow(3.38,2.28,5.55,1.55);arrow(9.68,2.28,7.5,1.55)
    box(4.24,.48,4.55,1.05,'F1 · Precision · Recall · AUPRC','Without PA 주 평가 / With PA 보조',PANEL)
    ax.text(6.5,.14,'라벨: Train 정상 선별 및 Validation 선정에 사용 · 모델 학습 손실에는 미사용',
            ha='center',fontsize=10.5,color=MUTED)
    save(fig,'04_model_protocol_dark','모델·평가 설계')


LABELS = {
 'ALL_8':'전체 8개','NO_FLOW_7':'유량 제외 7개',
 'FLOW_TEMP_3':'유량·온도 3개','VIB_ELEC_4':'진동 중심 4개',
 'AE_64_32_B8_baseline':'64-32-B8','AE_16_8_B2':'16-8-B2',
 'AE_32_16_B2':'32-16-B2','AE_32_16_B3':'32-16-B3'
}


def model_compare(df, kind, order, fname, title, subtitle):
    pivot = df.pivot(index=kind,columns='mode',values='f1_without_pa')
    raw = pivot.loc[order,'raw'].to_numpy(float)
    smooth = pivot.loc[order,'mean_30'].to_numpy(float)
    fig,ax = make_ax((10.6,5.6))
    xx=np.arange(len(order)); ww=.35
    b1=ax.bar(xx-ww/2,raw,ww,color=BLUE,label='Raw')
    b2=ax.bar(xx+ww/2,smooth,ww,color=TEAL,label='Mean 30')
    annotate_bars(ax,b1,decimals=3);annotate_bars(ax,b2,decimals=3)
    ax.set_xticks(xx,[LABELS.get(s,s) for s in order],fontsize=11)
    ax.set_ylim(0,.9)
    style(ax,title,subtitle,ylabel='Validation F1 (Without PA)')
    legend(ax,loc='upper right',ncol=2)
    fig.tight_layout(pad=2.3)
    save(fig,fname,title)


def fig05_ablation():
    df=load_csv(S5/'01_sensor_ablation_metrics.csv',['sensors','mode','f1_without_pa'])
    model_compare(df,'sensors',['ALL_8','NO_FLOW_7','FLOW_TEMP_3','VIB_ELEC_4'],
                  '05_sensor_ablation_dark','센서 조합별 F1','Step 5 · 동일한 평가 프로토콜')


def fig06_architecture():
    df=load_csv(S6/'01_architecture_metrics.csv',['architecture','mode','f1_without_pa'])
    model_compare(df,'architecture',['AE_64_32_B8_baseline','AE_16_8_B2',
                  'AE_32_16_B2','AE_32_16_B3'],
                  '06_ae_architecture_dark','Autoencoder 구조 최적화','Step 6 · 유량·모터 온도·유체 온도 3개 고정')


def get_test():
    df=load_csv(S7/'01_final_test_metrics.csv',
                ['model','protocol','precision','recall','f1','AUPRC_AP'])
    models=['IsolationForest','MaxAbsZscore','AE_32_16_B3_Mean30']
    no=df[df.protocol=='WITHOUT_PA'].set_index('model')
    yes=df[df.protocol=='WITH_PA'].set_index('model')
    if any(m not in no.index or m not in yes.index for m in models):
        raise ValueError('Step 7의 세 모델 또는 PA 결과가 누락됐습니다.')
    return models,no,yes


def fig07_table(manifest):
    models,no,yes=get_test()
    names=['Isolation Forest','Z-score','최종 AE']
    metrics=['Precision','Recall','F1 Without PA','AUPRC (AP)','F1 With PA']
    arr=np.array([[no.loc[m,'precision'] for m in models],
                  [no.loc[m,'recall'] for m in models],
                  [no.loc[m,'f1'] for m in models],
                  [no.loc[m,'AUPRC_AP'] for m in models],
                  [yes.loc[m,'f1'] for m in models]],dtype=float)
    fig,ax=plt.subplots(figsize=(12.2,6.4))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ax.axis('off')
    ax.text(.03,.92,'최종 Test 성능 비교',color=TEXT,size=22,weight='bold',transform=ax.transAxes)
    ax.text(.03,.85,'모든 모델의 고정 Threshold · PA 적용 전이 주 평가',
            color=MUTED,size=11,transform=ax.transAxes)
    cells=[[metrics[i]]+[f'{v:.4f}' for v in arr[i]] for i in range(5)]
    tb=ax.table(cellText=cells,colLabels=['지표']+names,cellLoc='center',
                colWidths=[.26,.25,.20,.24],bbox=[.035,.24,.93,.52])
    tb.auto_set_font_size(False);tb.set_fontsize(13)
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor(BORDER);cell.set_linewidth(.9)
        cell.get_text().set_color(TEXT)
        if r==0:
            cell.set_facecolor(PANEL_2);cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor(PANEL if r%2 else '#142B3D')
            if c==3:
                cell.set_facecolor('#17414C')
    # 각 행의 최고 수치만 강조. Recall은 Z-score가 최고.
    for i in range(5):
        winner=int(np.nanargmax(arr[i]))+1
        tb[(i+1,winner)].get_text().set_weight('bold')
        tb[(i+1,winner)].get_text().set_color(CYAN)
    test=manifest[manifest.split=='test']
    n=int(test.rows.sum());a=int(test.anomaly_rows.sum())
    baseline=2*a/(n+a)
    ax.text(.04,.15,f'Test {len(test)}개 파일 / {n:,}시점 / 이상 {a:,}시점',
            size=12,color=MUTED,transform=ax.transAxes)
    ax.text(.04,.09,f'참고: 항상 이상 예측 F1 = {baseline:.4f} (Without PA)',
            size=11,color=CYAN,transform=ax.transAxes)
    save(fig,'07_test_metrics_table_dark','최종 Test 지표표')


def fig08_pa():
    models,no,yes=get_test()
    xs=np.arange(3); ww=.35
    fig,ax=make_ax((10.6,5.5))
    b1=ax.bar(xs-ww/2,[no.loc[m,'f1'] for m in models],ww,color=BLUE,label='Without PA')
    b2=ax.bar(xs+ww/2,[yes.loc[m,'f1'] for m in models],ww,color=ORANGE,label='With PA')
    annotate_bars(ax,b1);annotate_bars(ax,b2)
    ax.set_xticks(xs,['Isolation Forest','Z-score','최종 AE'])
    ax.set_ylim(0,1.04)
    style(ax,'Point Adjustment 적용 전후 F1','최종 Test · PA는 평가 보정이며 실시간 예측값 수정이 아님',ylabel='Test F1')
    legend(ax,loc='upper left',ncol=2)
    fig.tight_layout(pad=2.3)
    save(fig,'08_test_pa_comparison_dark','PA 적용 전후')


def fig09_group_fpr():
    df=load_csv(S8/'02_group_diagnostics.csv',['model','group','FPR'])
    gr=['other','valve1','valve2']; xx=np.arange(3); ww=.35
    ifr=df[df.model=='IsolationForest'].set_index('group')
    ae=df[df.model=='AE_32_16_B3_Mean30'].set_index('group')
    fig,ax=make_ax((10.3,5.4))
    b1=ax.bar(xx-ww/2,[ifr.loc[g,'FPR']*100 for g in gr],ww,color=BLUE,label='Isolation Forest')
    b2=ax.bar(xx+ww/2,[ae.loc[g,'FPR']*100 for g in gr],ww,color=TEAL,label='최종 AE')
    annotate_bars(ax,b1,suffix='%',decimals=1);annotate_bars(ax,b2,suffix='%',decimals=1)
    ax.set_xticks(xx,gr);ax.set_ylim(0,84)
    style(ax,'Test 그룹별 정상 오탐률','Without PA · 낮을수록 좋음',ylabel='FPR (%)')
    legend(ax,loc='upper left')
    fig.tight_layout(pad=2.3)
    save(fig,'09_test_group_fpr_dark','그룹별 오탐률')


def fig10_delay():
    df=load_csv(S8/'04_event_summary.csv',['model','mean_delay_samples'])
    rows=df.set_index('model'); models=['MaxAbsZscore','IsolationForest','AE_32_16_B3_Mean30']
    values=[float(rows.loc[m,'mean_delay_samples']) for m in models]
    fig,ax=make_ax((10.3,5.4))
    bars=ax.bar(['Z-score','Isolation Forest','최종 AE'],values,
                color=[ORANGE,BLUE,TEAL],width=.55)
    ax.set_ylim(0,max(values)*1.28)
    annotate_bars(ax,bars,decimals=2,dy=7)
    style(ax,'이상 이벤트 최초 탐지 지연','Test 7개 이벤트 · 샘플 수 기준, 초 단위가 아님',
          ylabel='평균 최초 탐지 지연 (시점 수)')
    # 큰 지연과 비교해 작은 두 값을 놓치지 않도록 수치를 별도 강조
    ax.text(.01,.93,f'IF {values[1]:.2f}시점  |  Z-score {values[0]:.2f}시점  |  AE {values[2]:.2f}시점',
            transform=ax.transAxes,color=MUTED,fontsize=11,va='top')
    fig.tight_layout(pad=2.3)
    save(fig,'10_test_detection_delay_dark','최초 탐지 지연')


def select_f1(df, conditions):
    sel=df
    for column,value in conditions.items():
        sel=sel[sel[column]==value]
    if len(sel)!=1:
        raise ValueError(f'F1 자료에서 유일한 항목을 찾지 못함: {conditions}')
    return float(sel.iloc[0]['f1_without_pa'])


def fig11_progress():
    step2=load_csv(S2/'02_validation_metrics.csv',['model','metric_protocol','f1'])
    sr=step2[(step2.model=='IsolationForest') & (step2.metric_protocol=='WITHOUT_PA')]
    if len(sr)!=1: raise ValueError('Step2 IsolationForest Without PA 결과 누락')
    step5=load_csv(S5/'01_sensor_ablation_metrics.csv',['sensors','mode','f1_without_pa'])
    step6=load_csv(S6/'01_architecture_metrics.csv',['architecture','mode','f1_without_pa'])
    values=[float(sr.iloc[0].f1),
            select_f1(step5,{'sensors':'ALL_8','mode':'raw'}),
            select_f1(step5,{'sensors':'ALL_8','mode':'mean_30'}),
            select_f1(step5,{'sensors':'FLOW_TEMP_3','mode':'mean_30'}),
            select_f1(step6,{'architecture':'AE_32_16_B3','mode':'mean_30'})]
    labels=['IF 기준','8센서 AE','Mean30','3센서 선택','AE 구조 최적화']
    fig,ax=make_ax((11.5,5.5))
    xx=np.arange(5)
    ax.plot(xx,values,color=CYAN,linewidth=3,marker='o',markersize=9,
            markerfacecolor=BG,markeredgewidth=2.5)
    ax.fill_between(xx,values,min(values)-.04,color=CYAN,alpha=.09)
    for x,v in zip(xx,values):
        ax.text(x,v+.011,f'{v:.4f}',ha='center',color=TEXT,fontsize=12,weight='bold')
    ax.set_xticks(xx,labels)
    ax.set_ylim(min(values)-.055,max(values)+.065)
    style(ax,'데이터 분석부터 모델 최적화까지','같은 Validation 분할 · Without PA F1 · 독립 Test와 구분',
          ylabel='Validation F1')
    fig.tight_layout(pad=2.3)
    save(fig,'11_validation_f1_progress_dark','Validation F1 개선 과정')


def make_preview():
    cols=3; cw=480; ch=305; header=72
    rows=math.ceil(len(CREATED)/cols)
    canvas=Image.new('RGB',(cols*cw+40,header+rows*ch+20),BG)
    draw=ImageDraw.Draw(canvas)
    fontpath=next((p for p in [
        r'C:\Windows\Fonts\malgun.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    ] if Path(p).exists()),None)
    font=ImageFont.truetype(fontpath,21) if fontpath else ImageFont.load_default()
    small=ImageFont.truetype(fontpath,15) if fontpath else ImageFont.load_default()
    draw.text((25,20),'SKAB · PPT DARK NAVY FIGURES',fill=TEXT,font=font)
    for i,(fname,desc) in enumerate(CREATED):
        x=20+(i%cols)*cw; y=header+(i//cols)*ch
        draw.rounded_rectangle((x,y,x+cw-15,y+ch-12),radius=12,
                               fill=PANEL,outline=BORDER,width=2)
        draw.text((x+12,y+10),f'{i+1:02d}  {desc}',fill=TEXT,font=small)
        with Image.open(OUT/f'{fname}.png') as im:
            im=im.convert('RGB')
            im.thumbnail((cw-36,ch-62))
            pos=(x+(cw-15-im.width)//2,y+40+(ch-60-im.height)//2)
            canvas.paste(im,pos)
    out=OUT/'00_preview_all_dark.png';canvas.save(out)
    print(f'전체 미리보기 저장: {out}')
    if os.name=='nt':
        try: os.startfile(str(out))
        except OSError: pass


def main():
    print('='*65)
    print('SKAB PPT 11개 그림 | DARK NAVY | 모델 재학습 없음')
    print('저장 경로:',OUT)
    print('='*65)
    manifest=load_csv(S2/'01_split_manifest.csv',
                      ['file','group','split','rows','anomaly_rows'])
    fig01_dataset(manifest)
    fig02_sensor_shift()
    fig03_real_timeseries(manifest)
    fig04_protocol(manifest)
    fig05_ablation()
    fig06_architecture()
    fig07_table(manifest)
    fig08_pa()
    fig09_group_fpr()
    fig10_delay()
    fig11_progress()
    make_preview()
    print(f'완료: PNG 11개, SVG 11개, 미리보기 1개 | {OUT}')


if __name__=='__main__':
    main()
