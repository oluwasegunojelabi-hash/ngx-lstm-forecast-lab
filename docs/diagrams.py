import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, FancyArrowPatch
plt.rcParams['font.family'] = 'Liberation Serif'; plt.rcParams['font.size'] = 10
NAVY='#1F3A5F'; EDGE='#34495E'; BLUE='#DCE8F5'; GREEN='#DDF0E3'; ORANGE='#FBE7CF'; GREY='#EEEEEE'; RED='#F6D9D6'
def box(ax,x,y,w,h,t,fc=BLUE,fs=9.5,bold=False,r=0.05):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.01,rounding_size={r}",fc=fc,ec=EDGE,lw=1.2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(ax,x1,y1,x2,y2,style='-|>',color=EDGE,ls='-',lw=1.3):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=12,color=color,lw=lw,linestyle=ls))
def canvas(w,h):
    f,a=plt.subplots(figsize=(w,h)); a.set_xlim(0,w); a.set_ylim(0,h); a.axis('off'); return f,a

# ---- architecture
f,a=canvas(9.6,5.6)
box(a,0.1,4.2,8.8,1.0,'Web browser: single-page dashboard (HTML, CSS, JavaScript, Chart.js)\nstock selector  |  next-day forecast cards  |  test-period chart  |  accuracy table',GREEN)
for i,t in enumerate(['/api/stocks','/api/performance/<symbol>','/api/forecast/<symbol>','/api/health']):
    box(a,0.1+i*2.22,2.95,2.1,0.75,t,BLUE,9)
box(a,0.1,1.75,4.35,0.8,'Results store (results.json)\ntest forecasts, metrics, ARIMA next-day value',ORANGE)
box(a,4.55,1.75,4.35,0.8,'Inference pipeline (ngx_pipeline.py)\nindicator features, scaling, 20- or 30-day window',ORANGE)
box(a,0.1,0.3,2.8,1.0,'Experiment outputs\nmetrics, statistical tests,\nbaseline forecasts',GREY)
box(a,3.1,0.3,2.8,1.0,'Cleaned daily data\n5 x CSV (OHLCV)\nto 16 May 2025',GREY)
box(a,6.1,0.3,2.8,1.0,'Trained LSTM models\n10 x .keras + scaler .json\n(Model A and B, 5 stocks)',GREY)
arr(a,4.5,4.2,4.5,3.72,style='<|-|>')
arr(a,1.15,2.95,1.15,2.57); arr(a,3.35,2.95,3.35,2.57)             # stocks, performance -> results store
arr(a,5.6,2.95,5.6,2.57)                                           # forecast -> pipeline
arr(a,5.2,2.95,4.1,2.57,ls='--')                                   # forecast -> results store (ARIMA value, last close)
arr(a,1.5,1.75,1.5,1.32)                                           # results store -> experiment outputs
arr(a,5.2,1.75,4.5,1.32); arr(a,7.6,1.75,7.5,1.32)                 # pipeline -> data, models
for y,t in ((4.7,'Presentation'),(3.33,'Flask API'),(2.15,'Logic'),(0.8,'Files')):
    a.text(9.35,y,t,rotation=270,ha='center',va='center',fontsize=9.5,fontweight='bold',color=NAVY)
f.savefig('fig_architecture_sys.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(f)

# ---- use case
f,a=canvas(8.6,5.0)
a.add_patch(FancyBboxPatch((2.4,0.2),5.9,4.6,boxstyle="round,pad=0.01,rounding_size=0.1",fc='#FAFAFA',ec=EDGE,lw=1.4)); a.text(5.35,4.55,'NGX LSTM Forecast Lab',ha='center',fontweight='bold',color=NAVY,fontsize=11)
ucs=[('View next-day forecasts',3.85),('Switch between stocks',3.1),('Compare test-period forecasts\n(chart, toggle series)',2.3),('View accuracy table\n(MAE, RMSE, R², MAPE, DA)',1.45),('Read effect of technical\nindicators (Model B vs A)',0.7)]
for t,y in ucs:
    a.add_patch(Ellipse((5.35,y),3.9,0.62,fc=BLUE,ec=EDGE,lw=1.1)); a.text(5.35,y,t,ha='center',va='center',fontsize=9.2,linespacing=1.15)
a.add_patch(Circle((0.9,2.5),0.22,fc='white',ec=EDGE,lw=1.4)); a.plot([0.9,0.9],[2.28,1.6],color=EDGE,lw=1.4); a.plot([0.4,1.4],[2.0,2.0],color=EDGE,lw=1.4); a.plot([0.9,0.5],[1.6,1.0],color=EDGE,lw=1.4); a.plot([0.9,1.3],[1.6,1.0],color=EDGE,lw=1.4)
a.text(0.9,0.7,'Investor / analyst /\nstudent (user)',ha='center',fontsize=9.5)
for t,y in ucs: a.plot([1.4,3.4],[2.0,y],color=EDGE,lw=0.9)
f.savefig('fig_usecase.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(f)

# ---- sequence
f,a=canvas(9.0,5.0)
names=['Browser','Flask API','Inference\npipeline','Model files\n(.keras)','Data / results\nfiles']; xs=[0.9,2.8,4.7,6.6,8.2]
for n,x in zip(names,xs):
    box(a,x-0.7,4.2,1.4,0.6,n,BLUE,9); a.plot([x,x],[0.2,4.2],color='#9AA7B4',lw=1,ls='--')
msgs=[(0,1,3.85,'GET /api/forecast/GTCO'),(1,4,3.4,'read results.json (ARIMA next-day value, last close)'),(1,2,2.95,'predict_next_close(GTCO, A / B)'),
      (2,4,2.5,'load CSV, compute indicators, scale last window'),(2,3,2.05,'load model, predict (cached after first call)'),
      (2,1,1.6,'forecast in naira'),(1,0,1.15,'JSON: four forecasts, change %, date, disclaimer'),(0,0,0.65,'draw cards, chart and table')]
for s,e,y,t in msgs:
    if s==e: a.text(xs[s]+0.1,y,t,fontsize=8.8,va='center'); a.add_patch(FancyArrowPatch((xs[s],y+0.12),(xs[s]+0.0,y-0.12),arrowstyle='-|>',mutation_scale=9,color=EDGE)); continue
    arr(a,xs[s],y,xs[e],y,ls='-' if s<e else '--'); a.text((xs[s]+xs[e])/2,y+0.09,t,ha='center',fontsize=8.6)
f.savefig('fig_sequence.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(f)
print('ok')
