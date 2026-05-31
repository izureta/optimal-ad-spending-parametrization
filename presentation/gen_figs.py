"""Clean single-message presentation figures (large fonts, Russian)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': 0.25})
NAVY='#102C68'; GREEN='#2E7D44'; BLUE='#2456A6'; RED='#B23A48'; ORANGE='#DD8452'; GREY='#8C8C8C'
RU = {'power_law':'Степенная','hill':'Хилла','piecewise_pl':'Кусочная','mono_spline':'Сплайн','gp_mono':'GP'}
COL = {'power_law':GREY,'hill':ORANGE,'piecewise_pl':'#9A8AC4','mono_spline':BLUE,'gp_mono':GREEN}
ORD = ['gp_mono','hill','mono_spline','piecewise_pl','power_law']

OUT='/tmp/deck/assets/'

# ── 1. Oracle fit quality (2nd price) — measured medians ─────────────
oracle = {'gp_mono':0.004,'hill':0.044,'mono_spline':0.113,'power_law':0.146,'piecewise_pl':0.155}
fig,ax=plt.subplots(figsize=(8.2,4.6))
ks=sorted(oracle,key=lambda k:oracle[k])
ax.barh([RU[k] for k in ks],[oracle[k] for k in ks],color=[COL[k] for k in ks])
for i,k in enumerate(ks): ax.text(oracle[k]+0.003,i,f'{oracle[k]:.3f}',va='center',fontsize=14,fontweight='bold')
ax.invert_yaxis(); ax.set_xlabel('wrRMSE (медиана, ниже — точнее)'); ax.set_xlim(0,0.19)
ax.set_title('Качество подгонки на плотных данных (2-я цена)',fontweight='bold',color=NAVY)
plt.tight_layout(); plt.savefig(OUT+'p1_oracle.png',bbox_inches='tight'); plt.close()
print('p1_oracle')

# ── 2. Data-efficiency sweep: type2 wrRMSE vs N_buckets ──────────────
d=pd.read_csv('/Users/iliakruchinin/code-repositories/Diplom/results/sweep_results.csv')
t2=d[(d.sampling=='type2')&(d.weighted==True)]
fig,ax=plt.subplots(figsize=(8.2,4.8))
for m in ORD:
    g=t2[t2.model==m].groupby('N_buckets')['rRMSE'].median()
    ax.plot(g.index,g.values,'o-',color=COL[m],lw=2.4,ms=7,label=RU[m])
ax.set_xlabel('Число бакетов (объём исследующих данных)')
ax.set_ylabel('wrRMSE (медиана)')
ax.set_ylim(0,0.6)
ax.set_title('Эффективность по данным: исследующее сэмплирование',fontweight='bold',color=NAVY)
ax.legend(frameon=False,fontsize=13,ncol=2)
plt.tight_layout(); plt.savefig(OUT+'p1_sweep.png',bbox_inches='tight'); plt.close()
print('p1_sweep')

# ── 3. Meta comparison bar (prognosis by features) ──────────────────
meta={'GPMeta\n(CatBoost)':0.057,'HillMeta\n(CatBoost)':0.085,'GPMeta\n(Ridge)':0.117,
      'CatBoostDirect\n(без структуры)':0.129,'HillMeta\n(Ridge)':0.148}
mc=['#2E7D44','#3E8E55','#7FA8C9','#B23A48','#C98C95']
fig,ax=plt.subplots(figsize=(8.6,4.7))
ks=list(meta); ax.bar(ks,[meta[k] for k in ks],color=mc,width=0.62)
for i,k in enumerate(ks): ax.text(i,meta[k]+0.004,f'{meta[k]:.3f}',ha='center',fontsize=13,fontweight='bold')
ax.set_ylabel('wrRMSE (медиана)'); ax.set_ylim(0,0.17)
ax.axhline(0.129,color=RED,ls='--',lw=1.2,alpha=0.6)
ax.set_title('Прогноз S(λ) по рыночным признакам: мета-модели',fontweight='bold',color=NAVY)
ax.tick_params(axis='x',labelsize=11)
ax.annotate('в 2.3× точнее\ngeneric-бустинга',xy=(0,0.057),xytext=(1.3,0.02),
            fontsize=13,color=GREEN,fontweight='bold',
            arrowprops=dict(arrowstyle='->',color=GREEN,lw=1.6))
plt.tight_layout(); plt.savefig(OUT+'p1_meta.png',bbox_inches='tight'); plt.close()
print('p1_meta')

# ── 4. BiCB downstream bars: Revenue per model ──────────────────────
dn={'HillMeta':50855,'GPMeta':50798,'SplineMeta':50796,'LightGBM':48524}
dc={'HillMeta':GREEN,'GPMeta':GREEN,'SplineMeta':GREEN,'LightGBM':RED}
fig,ax=plt.subplots(figsize=(7.6,4.6))
ks=list(dn); ax.bar(ks,[dn[k] for k in ks],color=[dc[k] for k in ks],width=0.6)
for i,k in enumerate(ks): ax.text(i,dn[k]+120,f'{dn[k]:,}'.replace(',',' '),ha='center',fontsize=13,fontweight='bold')
ax.set_ylim(47000,51800); ax.set_ylabel('Ценность кампании (конверсии)')
ax.set_title('Downstream BiCB: полный прогон Algorithm 1',fontweight='bold',color=NAVY)
ax.text(1.5,47350,'структурные (гладкие) → +4.8% над бустингом',fontsize=12,color=GREEN,fontweight='bold',ha='center')
plt.tight_layout(); plt.savefig(OUT+'p2_revenue.png',bbox_inches='tight'); plt.close()
print('p2_revenue')
print('DONE')
