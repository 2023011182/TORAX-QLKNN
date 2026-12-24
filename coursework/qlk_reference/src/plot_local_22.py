"""Generate the 22 MW local refinement figure directly from paired profile errors."""
import csv,os,json,hashlib,subprocess,warnings
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from export_checked import D,sha
base=D/'deliverables/diagnostics/local_grid_22'
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=base,check=True)
assert sha(base/'matched.csv')=='ad7f9102fd4b9e895ae3fa45212359e787f6a06d0182226f7f32028d07b253ae'
v=json.loads((base/'summary.json').read_text())
data=list(csv.DictReader((base/'matched.csv').open()))
font='WenQuanYi Zen Hei'
font_manager.findfont(font,fallback_to_default=False)
warnings.filterwarnings("error",message="Glyph .* missing.*")
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':12})
fig=plt.figure(figsize=(13.2,9.2),dpi=160,facecolor='white')
navy='#132e49';dim='#405a72'
labels=[]
def caption(x,y,s,sz,color=navy,weight='normal',align='left'):
    labels.append(fig.text(x,y,s,fontsize=sz,color=color,fontweight=weight,ha=align,va='center'))
caption(.055,.95,'22 MW   /   \u7535\u5b50\u6e29\u5ea6\u5256\u9762\u5bf9\u65f6\u95f4\u6b65\u957f\u7684\u654f\u611f\u6027',22,weight='bold')
caption(.055,.90,'\u5404\u7ec4\u4ece 18 \u79d2\u7684\u540c\u4e00\u72b6\u6001\u548c\u65f6\u95f4\u79ef\u5206\u5386\u53f2\u51fa\u53d1\uff0c\u8fde\u7eed\u8ba1\u7b97\u81f3 20 \u79d2\u3002\u7eb5\u8f74\u4e3a\u4f53\u79ef\u52a0\u6743\u7684\u76f8\u5bf9\u5747\u65b9\u6839\u5dee\u5f02\u3002',13,dim)
caption(.055,.844,'\u6b65\u957f\u5bf9\u6bd4',12,dim)
caption(.242,.844,'\u5256\u9762\u5dee\u5f02\uff08%\uff09',12,dim)
caption(.825,.844,'\u533a\u95f4\u5cf0\u503c',12,dim,align='center')
caption(.93,.844,'20 \u79d2\u65f6',12,dim,align='center')
for j,(name,clr,style,sym) in enumerate([('h/2 \u4e0e h/4','#2165a5','-','o'),('h/2 \u4e0e h/8','#ac4916','--','s'),('h/4 \u4e0e h/8','#116e65','-.','D')]):
    item=v['results'][j]
    pts=[(float(z['time_s']),float(z['Te_pct']))for z in data if z['pair']==item['pair']]
    t,y=np.array([(18.,0.)]+pts).T
    assert y.max()==item['peak_pct'][1] and y[-1]==item['at_20s_pct'][1] and t[-1]==20
    b=.642-.226*j
    ax=fig.add_axes([.237,b,.504,.171])
    ax.set_xlim(18,20.02);ax.set_ylim(0,1.42)
    ax.set_facecolor('#f3f7fa')
    ax.set_xticks([18,18.5,19,19.5,20]);ax.set_yticks([0,.5,1])
    ax.tick_params(axis='both',length=0,colors=dim,labelsize=10,pad=5,labelbottom=(j==2))
    for sp in ax.spines.values():sp.set_visible(False)
    ax.grid(axis='x',color='#dce5ec',ls=':',lw=.9,zorder=0)
    ax.axhline(1.,color='#833844',ls=(0,(2,3)),lw=1.3,zorder=1)
    ax.plot(t,y,ls=style,color=clr,lw=1.65,marker=sym,markevery=max(len(t)//10,1),ms=3.7,mew=1.,mfc='white',zorder=2)
    ax.plot(t[y.argmax()],y.max(),marker=sym,color=clr,ms=6,mec='white',mew=1.,zorder=3)
    ax.plot(t[-1],y[-1],marker=sym,color=clr,ms=5,mec='white',mew=1.,zorder=3)
    caption(.055,b+.103,name,15,clr,'bold')
    caption(.055,b+.061,f'{len(pts)} \u4e2a\u5bf9\u9f50\u65f6\u523b',11,dim)
    caption(.825,b+.102,f'{y.max():.3f}%',15,clr,'bold','center')
    caption(.825,b+.061,f'{t[y.argmax()]:.3f} \u79d2',10,dim,align='center')
    caption(.93,b+.102,f'{y[-1]:.3f}%',15,navy,'bold','center')
    if j==2:ax.set_xlabel('\u6a21\u62df\u65f6\u95f4\uff08\u79d2\uff09',color=dim,fontsize=11)
caption(.055,.092,'\u7ea2\u8272\u70b9\u7ebf\u6807\u51fa 1% \u53c2\u8003\u7ebf\u3002h \u4e3a\u539f\u7c97\u6b65\u957f\uff0ch/2 \u4e3a\u7559\u5b58\u8f68\u8ff9\u91c7\u7528\u7684\u6b65\u957f\u3002\u5404\u6bb5\u5b9e\u9645\u6b65\u957f\u968f\u65f6\u95f4\u53d8\u5316\u3002',11.5,dim)
caption(.055,.052,'\u5cf0\u503c\u51fa\u73b0\u5728\u4e24\u4e2a\u5bfc\u51fa\u65f6\u523b\u4e4b\u95f4\u3002\u68c0\u67e5\u4ec5\u8986\u76d6 18 \u81f3 20 \u79d2\uff0c\u672a\u66ff\u6362\u539f\u59cb\u8f68\u8ff9\u4e2d\u7684\u4efb\u4f55\u4e00\u5e27\u3002',11.5,dim)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
bb=[z.get_window_extent(renderer)for z in labels]
assert all(a.x0>=0 and a.x1<fig.bbox.x1 and a.y0>=0 and a.y1<fig.bbox.y1 for a in bb)
assert not any(z.overlaps(w)for i,z in enumerate(bb)for w in bb[i+1:])
fig.savefig(base/'electron_temperature_18_20.png',dpi=160)
plt.close(fig)
with Image.open(base/'electron_temperature_18_20.png')as f:
    assert f.width>=2100 and f.height>=1470
    f.verify()
text="""22 MW \u53c2\u8003\u8f68\u8ff9\u7684\u4f7f\u7528\u8303\u56f4

\u4fdd\u7559\u539f\u59cb 80 \u79d2\u8f68\u8ff9\u3002\u5168\u7a0b\u7c97\u6b65\u957f h \u4e0e\u7ec6\u6b65\u957f h/2 \u5728\u5171\u540c\u65f6\u95f4\u70b9\u7684\u79bb\u5b50\u6e29\u5ea6\u3001\u7535\u5b50\u6e29\u5ea6\u3001\u7535\u5b50\u5bc6\u5ea6\u6700\u5927\u52a0\u6743\u76f8\u5bf9\u5747\u65b9\u6839\u5dee\u5f02\u5206\u522b\u4e3a 0.884%\u30010.991% \u548c 0.912%\u3002\u6570\u636e\u6587\u4ef6\u4e2d\u7684\u5256\u9762\u6765\u81ea\u7ec6\u6b65\u957f\u8ba1\u7b97\u3002

\u5c40\u90e8\u52a0\u5bc6\u68c0\u9a8c\u4ece 18 \u79d2\u5f00\u59cb\uff0c\u6cbf\u7528\u8be5\u65f6\u523b\u7684\u7ec6\u6b65\u957f\u89e3\u548c\u79ef\u5206\u5386\u53f2\uff0c\u5c06\u7559\u5b58\u8f68\u8ff9\u6bcf\u4e00\u4e2a\u5b9e\u9645\u6b65\u957f\u7b49\u5206\u4e3a\u4e24\u6b65\u6216\u56db\u6b65\uff0c\u91cd\u65b0\u8c03\u7528 QuaLiKiz \u5e76\u8fde\u7eed\u63a8\u8fdb\u5230 20 \u79d2\u3002\u6bd4\u8f83\u65f6\u53ea\u53d6\u5b8c\u5168\u76f8\u540c\u7684\u7269\u7406\u65f6\u523b\u3002\u4ee5\u66f4\u7ec6\u7684\u8f68\u8ff9\u4f5c\u4e3a\u5206\u6bcd\uff0c\u5f84\u5411\u7f51\u683c\u6309\u4f53\u79ef\u52a0\u6743\u3002

\u539f\u7ec6\u6b65\u957f\u4e0e h/4 \u7684\u7535\u5b50\u6e29\u5ea6\u5256\u9762\u5dee\u5f02\u5728 18.800 \u79d2\u8fbe\u5230 1.189%\u3002\u4e0e h/8 \u6bd4\u8f83\u65f6\uff0c\u5cf0\u503c\u4e3a 1.244%\uff0c\u53d1\u751f\u5728 18.767 \u79d2\u3002\u4e24\u7ec4\u5404\u6709 6 \u4e2a\u5171\u540c\u65f6\u95f4\u70b9\u8fbe\u5230\u6216\u8d85\u8fc7 1%\u3002\u8fd9\u6bb5\u77ac\u6001\u5bf9\u6b65\u957f\u8f83\u654f\u611f\uff0c\u4e0d\u80fd\u5ba3\u79f0\u8be5\u6bb5\u5728\u8fdb\u4e00\u6b65\u51cf\u534a\u540e\u59cb\u7ec8\u6ee1\u8db3 1% \u6761\u4ef6\u3002

\u5728 20 \u79d2\u5bfc\u51fa\u5e27\uff0c\u539f\u7ec6\u6b65\u957f\u4e0e h/4\u3001h/8 \u7684\u7535\u5b50\u6e29\u5ea6\u5dee\u5f02\u5206\u522b\u4e3a 0.580% \u548c 0.664%\u3002\u4e24\u6863\u52a0\u5bc6\u89e3 h/4 \u4e0e h/8 \u7684\u533a\u95f4\u6700\u5927\u5dee\u5f02\u4e3a 0.464%\uff0c20 \u79d2\u65f6\u4e3a 0.132%\u3002\u8fd9\u6b21\u5c40\u90e8\u68c0\u67e5\u65e0\u6cd5\u754c\u5b9a 20 \u79d2\u4e4b\u540e\u7684\u8bef\u5dee\u3002

\u672c\u76ee\u5f55\u4e2d\u7684 matched.csv \u7ed9\u51fa\u6bcf\u4e2a\u5bf9\u9f50\u65f6\u523b\u7684\u4e09\u9879\u5256\u9762\u5dee\u5f02\uff0csummary.json \u8bb0\u5f55\u5cf0\u503c\u4e0e\u6821\u9a8c\u4fe1\u606f\uff0celectron_temperature_18_20.png \u5c55\u793a\u7535\u5b50\u6e29\u5ea6\u5bf9\u6bd4\u3002\u4e24\u4e2a\u65b0\u589e\u6b65\u957f\u7684\u72b6\u6001\u6587\u4ef6\u7559\u5728 results/independent_replay/refined22_a/results/ \u4e0b\u3002
"""
(base/'interpretation_zh.txt').write_text(text)
(base/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(base.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=base,check=True)
print('FIGURE_22_VERIFIED',len(labels),sha(base/'electron_temperature_18_20.png'))
