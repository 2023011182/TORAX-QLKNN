"""Figures computed from locked numerical records. No model fitting, smoothing, or imported images."""
from pathlib import Path
import json,csv,hashlib,sys,os,datetime,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, ticker, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
X=Path(__file__).resolve().parents[1];F=X/'figures_print';M=X/'metrics';R=X.parent/'qlk_reference/deliverables'
assert not sys.flags.optimize
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(*a):print('FIGURE',*a,flush=True)
font=font_manager.findfont('WenQuanYi Zen Hei',fallback_to_default=False)
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'WenQuanYi Zen Hei','mathtext.fontset':'dejavusans','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
'axes.labelsize':11,'axes.titlesize':12,'axes.titlepad':9,'axes.linewidth':.65,'font.size':10.8,'xtick.labelsize':10,'ytick.labelsize':10,
'axes.edgecolor':'#8090a3','axes.labelcolor':'#203049','xtick.color':'#354967','ytick.color':'#354967','text.color':'#15263b','axes.titlecolor':'#15263b',
'legend.frameon':False,'legend.fontsize':10.2,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42})
warnings.filterwarnings('error',message='Glyph .* missing.*')
navy='#273F64';blue='#1967AB';dark='#192739';orange='#C75A17';green='#008578';violet='#7B50A4';red='#A82D45';gray='#788495'
styles={
 'reference':(dark,'-',None),
 'official':(blue,(0,(6,3)),'s'),
 'point':(orange,(0,(3.5,1.7,1.,1.7)),'^'),
 'point_single':(violet,(0,(1.4,1.9)),'D'),
 'point_multi':(green,'-','o')}
labels={'reference':'QuaLiKiz \u53c2\u8003','official':'\u9884\u8bad\u7ec3','point':'\u9884\u8bad\u7ec3 + \u9010\u70b9','point_single':'\u9884\u8bad\u7ec3 + \u9010\u70b9 + \u5355\u6b65','point_multi':'\u9884\u8bad\u7ec3 + \u9010\u70b9 + \u591a\u6b65'}
fields=['Ti_keV','Te_keV','ne19'];units=np.array([1.,1.,1.e19])
titles=['\u79bb\u5b50\u6e29\u5ea6','\u7535\u5b50\u6e29\u5ea6','\u7535\u5b50\u5bc6\u5ea6']
units_txt=['keV','keV',r'$10^{19}\,\mathrm{m}^{-3}$']
starts=['point','official','random'];sourcecn=['\u9884\u8bad\u7ec3 + \u9010\u70b9','\u9884\u8bad\u7ec3','\u968f\u673a\u521d\u59cb\u5316']
mains=list(labels.keys())[1:]
def grids(ax):
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.63,color='#D8E1EA',alpha=.9)
 ax.tick_params(length=3,pad=4)
 ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5,min_n_ticks=3))
def profile(ax,x,y,k,idx):
 c,ls,m=styles[k]
 every=5 if len(x)>29 else 4
 ax.plot(x,y,lw=2.6 if k=='reference' else 1.45 if k=='point_multi'else 2.05 if k=='point_single'else 1.72,color=c,ls=ls,marker=m,markersize=4.2,mew=1.0,mfc='white' if k!='point_multi' else green,
     markevery=(idx%every,every),label=labels[k],alpha=.98 if k!='reference' else .84,zorder={'reference':3,'official':4,'point':5,'point_single':7,'point_multi':6}[k])
def legend(fig,ax,n=4):
 handles,txt=ax.get_legend_handles_labels()
 fig.legend(handles,txt,loc='upper center',bbox_to_anchor=(.5,.994),ncol=n,handlelength=3.5,handletextpad=.5,columnspacing=1.3,borderaxespad=0)
def serial(fig,slug,caption,sources):
 from matplotlib.ticker import FuncFormatter, ScalarFormatter
 if slug=='05_stepwise_contrast':
     for ax in fig.axes:
         formatter=ScalarFormatter(useMathText=False,useOffset=False)
         formatter.set_powerlimits((0,0))
         ax.yaxis.set_major_formatter(formatter)
 if slug=='08_gradient_signal':
     for ax in fig.axes:
         if ax.get_yscale()=='log':
             ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: ('1' if abs(v-1)<1e-8 else '1e'+str(int(round(np.log10(v)))))))
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer()
 W,H=fig.canvas.get_width_height()
 errors=[]
 for txt in fig.findobj(matplotlib.text.Text):
    if not txt.get_visible() or not txt.get_text():continue
    assert chr(92)+'u' not in txt.get_text(),('unrendered escape',slug)
    b=txt.get_window_extent(renderer)
    if b.x0<-1 or b.y0<-1 or b.x1>W+1 or b.y1>H+1:errors.append(txt.get_text())
 for ax in fig.axes:
    boxes=[txt.get_window_extent(renderer)for txt in ax.texts if txt.get_gid()=='bar_value']
    assert not any(v.overlaps(z)for i,v in enumerate(boxes)for z in boxes[:i]),('bar collision',slug)
 assert not errors,(slug,'text clipping',errors)
 dst=F/(slug+'.pdf')
 fig.savefig(dst,metadata={'Title':caption,'Subject':' | '.join(sha(i)[:16]for i in sources)},bbox_inches='tight',pad_inches=.075)
 plt.close(fig)
 assert dst.stat().st_size>8000
 manifest[slug]=dict(alt=caption,sha=sha(dst),sources={str(p.relative_to(X.parent)):sha(p)for p in sources},
     producer=sha(Path(__file__)),format='Vector PDF, raw points, markers and dashes, no fitted data.',creator='Codex-assisted numerical rendering',reviewer=None)
 log(slug,dst.stat().st_size)
def decimals(v):
 return f'{v:.4f}' if abs(v)<1 else f'{v:.3f}'if abs(v)<10 else f'{v:.2f}'
def annotate(ax,bars,sz=10):
 for b in bars:
    v=b.get_height()
    if not np.isfinite(v):continue
    ax.annotate(decimals(v),(b.get_x()+b.get_width()/2,v),textcoords='offset points',xytext=(0,4),ha='center',va='bottom',color=dark,fontsize=sz,gid='bar_value')
def show22():
 file=R/'diagnostics/local_grid_22/matched.csv'
 data=list(csv.DictReader(file.open()))
 fig,ax=plt.subplots(figsize=(10.4,3.45))
 fig.subplots_adjust(left=.09,right=.972,bottom=.19,top=.83)
 grids(ax)
 for i,(key,label,c,ls,m)in enumerate([('h2_h4','$h/2$ \u4e0e $h/4$',blue,(0,(5,2.5)),'s'),('h2_h8','$h/2$ \u4e0e $h/8$',orange,'-','o'),('h4_h8','$h/4$ \u4e0e $h/8$',green,(0,(1.4,1.8)),'^')]):
    rr=[a for a in data if a['pair']==key];t=np.array([float(a['time_s'])for a in rr]);y=np.array([float(a['Te_pct'])for a in rr])
    assert np.all(np.diff(t)>0) and t[-1]==20 and np.isfinite(y).all()
    ax.plot(t,y,color=c,lw=1.8,marker=m,ls=ls,ms=4.5,markevery=(2*i,9 if i<2 else 18),mfc='white',label=label)
    if key=='h2_h8':
        peak=int(np.argmax(y))
        ax.scatter([t[peak]],[y[peak]],s=26,color=c,zorder=6)
        ax.annotate(f'\u5cf0\u503c {y[peak]:.3f}%',(t[peak],y[peak]),xytext=(36,8),textcoords='offset points',fontsize=10,color=c,arrowprops={'arrowstyle':'-','color':c})
 ax.axhline(1,c=red,lw=1,ls=(0,(8,4)),label='1% \u68c0\u67e5\u7ebf')
 ax.set(xlim=(18,20.02),ylim=(0,1.5),xlabel='\u7269\u7406\u65f6\u95f4\uff08s\uff09',ylabel='\u7535\u5b50\u6e29\u5ea6\u5256\u9762\u76f8\u5bf9\u5dee\u5f02\uff08%\uff09')
 ax.set_xticks(np.arange(18,20.01,.25))
 legend(fig,ax,4)
 serial(fig,'01_time_refinement_22MW','22 MW \u5728 18 \u81f3 20 \u79d2\u7684\u7535\u5b50\u6e29\u5ea6\u5256\u9762\u65f6\u95f4\u52a0\u5bc6\u6bd4\u8f83\uff0c\u4e09\u6761\u7ebf\u4ec5\u8fde\u63a5\u5b9e\u9645\u5171\u540c\u65f6\u95f4\u70b9\u3002',[file])
def mainplots(doc):
 scores=doc['results']
 def rec(k,p):return next(r for r in scores if r['path']==k and r['MW']==p)
 f=M/'trajectory_metrics.json'
 good=[p for p in (17,21,23)if all(rec(k,p)['completed']for k in mains)]
 if not good:return
 fig,axes=plt.subplots(1,3,figsize=(10.4,4.2))
 fig.subplots_adjust(left=.067,right=.989,bottom=.25,top=.86,wspace=.33)
 for i,ax in enumerate(axes):
    grids(ax)
    vs=np.array([np.mean([rec(k,p)['rmse_'+fields[i]]for p in good])for k in mains])
    bars=ax.bar(np.arange(4),vs,width=.68,color=[styles[k][0]for k in mains],edgecolor='white',lw=.7)
    for b,pat in zip(bars,['','///','...','xx']):b.set_hatch(pat)
    annotate(ax,bars,9.35)
    ax.set_title(titles[i]+' RMSE\uff08'+units_txt[i]+'\uff09')
    ax.set_xticks(range(4),[labels[k].replace(' + ','\n+ ')for k in mains],fontsize=9.25)
    ax.set_ylim(0,max(vs)*1.24+1e-12)
 serial(fig,'02_primary_rmse','\u9884\u8bad\u7ec3\u53ca\u4e09\u79cd\u5fae\u8c03\u8def\u5f84\u5728\u5171\u540c\u5b8c\u6210\u7684\u6d4b\u8bd5\u5de5\u51b5\u4e0a\u7684\u7b49\u6743\u5e73\u5747\u5168\u7a0b\u5256\u9762\u8bef\u5dee\u3002',[f])
 fig,axes=plt.subplots(2,2,figsize=(10.9,6.35))
 fig.subplots_adjust(left=.077,right=.983,bottom=.067,top=.85,hspace=.5,wspace=.19)
 for j,ax in enumerate(axes.flat):
    grids(ax);xx=np.arange(3)
    ykey='rmse_'+fields[j] if j<3 else 'solver_score'
    title=titles[j]+' RMSE\uff08'+units_txt[j]+'\uff09' if j<3 else '\u4e09\u53d8\u91cf\u5f52\u4e00\u5316\u5747\u65b9\u8bef\u5dee'
    arr=[next(r[ykey]for r in doc['aggregate']if r['scope']==z+'_pair'and r['path']==z+'_'+m)for z in starts for m in ['single','multi']]
    y=np.array(arr,dtype=float).reshape(3,2)
    for i,(cl,lab) in enumerate([(violet,'\u8d77\u59cb\u6743\u91cd + \u5355\u6b65\u8bad\u7ec3'),(green,'\u8d77\u59cb\u6743\u91cd + \u591a\u6b65\u8bad\u7ec3')]):
        b=ax.bar(xx+(.19 if i else -.19),y[:,i],width=.36,color=cl,edgecolor='white',hatch='..'if i==0 else'//',label=lab)
        annotate(ax,b,9.5)
    for i in range(3):
        if not np.isfinite(y[i]).all():ax.text(i,.48,'\u65e0\u5171\u540c\u5de5\u51b5',transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
    ax.set_xticks(xx,sourcecn,fontsize=10);ax.set_title(title)
    ax.set_xlim(-.55,2.55)
    ax.set_ylim(0,np.nanmax(y)*1.28+1e-12 if np.any(np.isfinite(y))else 1)
 legend(fig,axes[0,0],2)
 serial(fig,'03_initialization_pairs','\u4e09\u79cd\u8d77\u59cb\u6743\u91cd\u4e0b\u7684\u5355\u6b65\u4e0e\u591a\u6b65\u8bef\u5dee\u3002\u5404\u7ec4\u9650\u5b9a\u5728\u914d\u5bf9\u6210\u529f\u7684\u6d4b\u8bd5\u529f\u7387\u3002',[f])
def traces(doc):
 data=list(csv.DictReader((M/'time_traces.csv').open(encoding='utf-8-sig')))
 fig,axes=plt.subplots(3,3,figsize=(11.75,7.7))
 fig.subplots_adjust(left=.085,right=.975,bottom=.086,top=.885,wspace=.28,hspace=.30)
 for j,p in enumerate([17,21,23]):
    for i in range(3):
        a=axes[j,i];grids(a)
        for idx,k in enumerate(mains):
            d=[r for r in data if r['path']==k and int(r['MW'])==p]
            if not d:continue
            profile(a,np.array([int(r['t_s'])for r in d]),np.array([float(r['rmse_'+fields[i]])for r in d]),k,idx)
        a.set(xlim=(0,81),xticks=[0,20,40,60,80])
        a.set_ylim(bottom=0)
        if not j:a.set_title(titles[i]+' RMSE\uff08'+units_txt[i]+'\uff09')
        if not i:a.set_ylabel(f'{p} MW')
        if j==2:a.set_xlabel('\u7269\u7406\u65f6\u95f4\uff08s\uff09')
 legend(fig,axes[0,0],4)
 serial(fig,'04_rmse_time','\u5404\u6d4b\u8bd5\u5de5\u51b5\u4e09\u4e2a\u5256\u9762\u7684\u9010\u65f6\u523b\u8bef\u5dee\u3002\u989c\u8272\u3001\u7b26\u53f7\u548c\u865a\u7ebf\u5171\u540c\u6807\u8bc6\u8bad\u7ec3\u8def\u5f84\u3002',[M/'time_traces.csv'])
 fig,axes=plt.subplots(1,3,figsize=(11.9,3.62))
 fig.subplots_adjust(left=.075,right=.969,bottom=.18,top=.735,wspace=.31)
 for i,a in enumerate(axes):
    grids(a)
    for j,(p,c,ls,m) in enumerate([(17,blue,'-','o'),(21,orange,(0,(5,2)),'^'),(23,green,(0,(1.5,1.8)),'s')]):
        sel=lambda k:{int(r['t_s']):float(r['rmse_'+fields[i]])for r in data if r['path']==k and int(r['MW'])==p}
        d,e=sel('point_single'),sel('point_multi');t=sorted(set(d)&set(e))
        a.plot(t,[d[u]-e[u]for u in t],label=f'{p} MW',c=c,ls=ls,lw=1.6,marker=m,markevery=(j,5),mfc='white',ms=4)
    a.axhline(0,lw=.86,c=dark)
    a.set(xlim=(0,81),xticks=[0,20,40,60,80],xlabel='\u7269\u7406\u65f6\u95f4\uff08s\uff09')
    a.ticklabel_format(style='sci',axis='y',scilimits=(-2,2),useMathText=True)
    a.set_title(titles[i]+'\uff08'+units_txt[i]+'\uff09')
 legend(fig,axes[0],3)
 serial(fig,'05_stepwise_contrast','\u9884\u8bad\u7ec3\u52a0\u9010\u70b9\u5fae\u8c03\u8d77\u70b9\u4e0b\u5355\u6b65\u8bef\u5dee\u51cf\u53bb\u591a\u6b65\u8bef\u5dee\u3002\u6b63\u6570\u8868\u793a\u591a\u6b65\u66f4\u51c6\u3002',[M/'time_traces.csv'])
def profileplots(doc):
 for p in (17,21,23):
    d={};sources=[]
    for k in mains:
        f=M/f'profiles_{k}_{p}.npz'
        with np.load(f)as z:
            d[k]=z['prediction']/units
            if 'reference'in d:np.testing.assert_array_equal(d['reference'],z['reference']/units)
            else:d['reference']=z['reference']/units
            rho=z['rho']
        sources.append(f)
    fig,axes=plt.subplots(3,3,figsize=(12,8.3))
    fig.subplots_adjust(left=.08,right=.986,bottom=.081,top=.89,hspace=.34,wspace=.235)
    for it,idx in enumerate([10,20,40]):
        for i in range(3):
            ax=axes[it,i];grids(ax)
            ax.axvspan(.25,.9,facecolor='#E6EFF2',alpha=.47,edgecolor='none',zorder=-3)
            for l,key in enumerate(labels):
                if len(d[key])>idx:profile(ax,rho,d[key][idx,:,i],key,l)
            ax.set(xlim=(0,1),xticks=[0,.2,.4,.6,.8,1.])
            ax.set_ylim(bottom=0)
            if i==0:ax.set_ylabel(str(idx*2)+' s')
            if it==0:ax.set_title(titles[i]+'\uff08'+units_txt[i]+'\uff09')
            if it==2:ax.set_xlabel('\u5f52\u4e00\u5316\u534a\u5f84 '+r'$\rho$')
    legend(fig,axes[0,0],5)
    serial(fig,f'profiles_{p}MW',f'{p} MW \u5728 20\u300140\u300180 \u79d2\u7684\u5168\u5f84\u5411\u5256\u9762\u3002\u9634\u5f71\u8868\u793a\u8ba1\u5206\u533a\u95f4\u3002',sources)
def valplot():
 fig=plt.figure(figsize=(10.45,4.54))
 grid=fig.add_gridspec(2,3,width_ratios=[1,1,1.07],height_ratios=[2.1,1],left=.092,right=.982,bottom=.15,top=.788,wspace=.37,hspace=.23)
 sources=[]
 for j,(k,name)in enumerate(zip(starts,sourcecn)):
    a=fig.add_subplot(grid[0,j] if j!=2 else grid[:,j])
    grids(a);curves=[]
    for l,(md,c,ls,m)in enumerate([('single',violet,(0,(5,2.5)),'s'),('multi',green,'-','o')]):
        vx=np.arange(0,121,20)
        fs=[X/f'runs/{k}/val_{md}_{i:03d}.json'for i in vx]
        sources+=fs
        ys=np.array([obj(g)['valid_until_s'if k=='random'else'score'] for g in fs],float)
        curves.append(ys)
        a.plot(vx,ys,label='\u5355\u6b65\u8bad\u7ec3'if not l else'\u591a\u6b65\u8bad\u7ec3',color=c,ls=ls,marker=m,lw=1.55 if l else 2.4,ms=3.7 if l else 6.6,mew=1.25,mfc=c if l else 'white',zorder=3 if l else 2)
    a.set(xlim=(-6,126),xticks=vx)
    a.set_title(('\u8d77\u70b9\u4e3a'+name) if k!='random' else '\u968f\u673a\u521d\u59cb\u5316 \u00b7 \u5b8c\u6210\u65f6\u957f\uff08s\uff09',fontsize=11.6)
    a.tick_params(axis='x',labelsize=9.5)
    if not j:
        a.set_ylabel('\u5f52\u4e00\u5316\u5747\u65b9\u8bef\u5dee',fontsize=10.7)
        legend(fig,a,2)
    if k!='random':
        a.tick_params(labelbottom=False)
        small=fig.add_subplot(grid[1,j])
        grids(small)
        d=(curves[0]-curves[1])*1.e3
        small.set(xlim=(-6,126),xticks=vx,xlabel='\u53c2\u6570\u66f4\u65b0\u6b21\u6570')
        small.set_ylim(min(-.14,np.min(d)-.1),max(.99,np.max(d)+.16))
        small.set_yticks([0,.5,1])
        small.tick_params(axis='x',labelsize=9.5)
        small.axhline(0,color=gray,ls=(0,(3,2)),lw=1.)
        small.plot(vx,d,marker='D',ms=4.1,lw=1.6,color=navy)
        if not j:small.set_ylabel('\u5dee\u503c\uff08$10^{-3}$\uff09',fontsize=10.2)
    else:
        a.set_ylim(0,85);a.set_yticks([0,20,40,60,80]);a.set_xlabel('\u53c2\u6570\u66f4\u65b0\u6b21\u6570')
        a.axhline(80,ls=(0,(3,3)),color=gray,lw=.9)
 serial(fig,'06_validation','19 MW \u9a8c\u8bc1\u3002\u524d\u4e24\u5217\u4e3a\u5f52\u4e00\u5316\u5747\u65b9\u8bef\u5dee\uff0c\u4e0b\u65b9\u5dee\u503c\u4e3a\u5355\u6b65\u51cf\u53bb\u591a\u6b65\uff0c\u53f3\u5217\u4e3a\u968f\u673a\u521d\u59cb\u5316\u8fd0\u884c\u5230\u7684\u6700\u540e\u5b8c\u6574\u8bc4\u5206\u65f6\u523b\u3002',sources)
def signal_figure():
 d=X/'checks/fixed_gradient_diagnostic'
 f=d/'all_windows.csv';doc=obj(d/'summary.json')
 assert sha(f)==doc['rows'] and doc['locked']==sha(X/'checks/locked_models.json')
 records=list(csv.DictReader(f.open(encoding='utf-8-sig')))
 assert len(records)==351 and all(row['accepted']=='True' for row in records)
 fig,ar=plt.subplots(3,2,figsize=(10.7,7.85))
 fig.subplots_adjust(left=.105,right=.979,bottom=.088,top=.878,hspace=.48,wspace=.20)
 for j,root in enumerate(('official','point','random')):
    src={'point':'\u9884\u8bad\u7ec3 + \u9010\u70b9','official':'\u9884\u8bad\u7ec3','random':'\u968f\u673a\u521d\u59cb\u5316'}[root]
    a,b=ar[j]
    for ax in (a,b):
        grids(ax);ax.set_xlim(-2,78);ax.set_xticks([0,12,24,36,48,60,72])
        if j==2:ax.set_xlabel('\u7a97\u53e3\u8d77\u70b9\uff08s\uff09')
    a.set_yscale('log');a.set_ylim(.0001,1.2)
    a.set_yticks([.0001,.001,.01,.1,1.])
    a.set_ylabel(r'$1-\cos(g_1,g_2)$',fontsize=12.5)
    b.set_ylim(0,3.55);b.set_yticks([0,1,2,3]);b.axhline(1,c=gray,ls=(0,(5,3)),lw=1.3)
    b.set_ylabel('\u591a\u6b65\u4e0e\u5355\u6b65\u7684\u8303\u6570\u6bd4',fontsize=10.6)
    s=doc['profiles'][root]
    a.set_title(src+'     \u4f59\u5f26\u4e2d\u4f4d\u6570 '+format(s['trajectory_cos']['median'],'.4f'),fontsize=11.4)
    b.set_title(src+'     \u8303\u6570\u6bd4\u4e2d\u4f4d\u6570 '+format(s['norm_ratio']['median'],'.3f'),fontsize=11.4)
    for p,col,marker,sz in [(18,blue,'o',26),(20,orange,'^',28),(22,green,'s',14)]:
        keep=sorted([v for v in records if v['root']==root and int(v['power'])==p],key=lambda z:float(z['start_s']))
        xx=[float(v['start_s'])for v in keep]
        assert xx==list(range(0,78,2))
        for ax,key in [(a,'trajectory_cos'),(b,'norm_ratio')]:
            val=np.asarray([float(v[key])for v in keep])
            if key=='trajectory_cos':val=1-val
            low,high=ax.get_ylim()
            assert min(val)>low and max(val)<high
            ax.scatter(xx,val,marker=marker,edgecolors=col,facecolors='none'if p!=22 else col,linewidths=1.05 if p!=22 else .55,alpha=.87,s=sz,label=str(p)+' MW')
 legend(fig,ar[0,0],3)
 serial(fig,'08_gradient_signal','\u56fa\u5b9a\u5404\u8d77\u59cb\u6743\u91cd\u540e\uff0c\u9010\u7a97\u53e3\u6bd4\u8f83\u5355\u6b65\u4e0e\u591a\u6b65\u7684\u8f68\u8ff9\u68af\u5ea6\u3002\u5de6\u56fe\u4e3a\u4e00\u51cf\u4f59\u5f26\u76f8\u4f3c\u5ea6\uff0c\u5bf9\u6570\u7eb5\u8f74\uff0c\u53f3\u56fe\u4e3a\u591a\u6b65\u4e0e\u5355\u6b65\u7684\u68af\u5ea6\u8303\u6570\u6bd4\u3002\u5404\u884c\u5747\u4e3a\u4e09\u4e2a\u8bad\u7ec3\u5de5\u51b5\u7684 117 \u4e2a\u7a97\u53e3\u3002',[f,d/'summary.json'])
def quality():
 src=[];fig,axes=plt.subplots(3,1,figsize=(11,6.55))
 fig.subplots_adjust(left=.103,right=.97,bottom=.103,top=.897,hspace=.22)
 for ip,(p,c,ls,mark)in enumerate([(17,blue,'-','s'),(20,orange,(0,(6,2.5)),'^'),(22,green,(0,(1.2,1.9)),'o')]):
    f=R/f'{p}MW/accepted_timesteps.json'
    src.append(f);d=obj(f)
    t=[q['t']for q in d]
    for j,ax in enumerate(axes):
        ax.plot(t,[100*y['maxdiff'][j]for y in d],color=c,lw=1.4,ls=ls,marker=mark,ms=4,markevery=(3*ip,max(8,len(d)//16)),mfc='white',label=f'{p} MW')
 for j,a in enumerate(axes):
    grids(a)
    a.axhline(1,lw=.9,ls=(0,(7,4)),color=red)
    a.set(xlim=(0,80),ylim=(0,1.06),ylabel=titles[j]+'\uff08%\uff09')
    a.set_yticks([0,.25,.5,.75,1])
 axes[-1].set_xlabel('\u5df2\u63a5\u53d7\u533a\u95f4\u7684\u7ed3\u675f\u65f6\u523b\uff08s\uff09')
 legend(fig,axes[0],3)
 serial(fig,'07_alignment_checks','17\u300120\u300122 MW \u5404\u5df2\u63a5\u53d7\u533a\u95f4\u7684\u6700\u5927\u5256\u9762\u76f8\u5bf9\u5dee\u5f02\uff0c\u6a2a\u8f74\u4e3a\u533a\u95f4\u7ed3\u675f\u65f6\u523b\u3002',src)
if __name__=='__main__':
 manifest={}
 show22()
 if '--validation-only'in sys.argv:
    valplot();signal_figure();(F/'validation_figure.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 elif '--reference-only'in sys.argv:
    (F/'reference_figure.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 else:
    doc=obj(M/'trajectory_metrics.json')
    assert len(doc['results'])==24
    quality();mainplots(doc);valplot();signal_figure()
    if (M/'time_traces.csv').is_file():traces(doc)
    profileplots(doc)
    (F/'figure_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    log('DONE',len(manifest))
