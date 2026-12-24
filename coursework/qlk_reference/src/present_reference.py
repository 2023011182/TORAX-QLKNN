"""Plot accepted, directly computed states. The preview never creates a release."""
from export_checked import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib as mpl
from matplotlib.colors import Normalize
mpl.rcParams.update({'font.family':['DejaVu Sans','WenQuanYi Zen Hei'],'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'axes.titlesize':13,'axes.titlepad':12,'axes.labelsize':11,'axes.unicode_minus':False})
ink='#152c42'
muted='#425873'
styles=[('#546578','-', 'o'),('#bd4d2b','--','s'),('#096c74','-.','^'),('#784697',':','D'),('#1752aa',(0,(6,2,1,2,1,2)),'v')]
titles=['\u79bb\u5b50\u6e29\u5ea6','\u7535\u5b50\u6e29\u5ea6','\u7535\u5b50\u5bc6\u5ea6']
units=['keV','keV','10\u00b9\u2079 m\u207b\u00b3']
def render(c,f,u,power,dst,preview=False):
    t=u['t_s']
    rho=u['rho']
    end=int(round(t[-1]))
    sel=[0,1,10,25,40] if not preview else np.unique(np.rint(np.linspace(0,len(t)-1,5)).astype(int))
    prefix='\u9636\u6bb5\u68c0\u67e5  \u00b7  ' if preview else ''
    assert preview or (len(t)==41 and end==80)
    fig=plt.figure(figsize=(14,12),facecolor='white')
    spec=fig.add_gridspec(3,2,left=.083,right=.965,bottom=.092,top=.864,hspace=.48,wspace=.29,width_ratios=[1.08,1])
    fig.text(.08,.942,f'{prefix}{power:g} MW  |  \u6258\u5361\u9a6c\u514b\u8f93\u8fd0\u53c2\u8003\u8f68\u8ff9',fontsize=23,weight='bold',color=ink)
    fig.text(.08,.905,f'TORAX + QuaLiKiz     /     0\u2013{end} \u79d2     /     \u6bcf 2 \u79d2\u4fdd\u5b58\u4e00\u4e2a\u5b9e\u7b97\u72b6\u6001     /     25 \u4e2a\u5f84\u5411\u7f51\u683c\u5355\u5143',fontsize=12,color=muted)
    for i,k in enumerate(names):
        z=u[k]/(1.e19 if i==2 else 1.)
        left=fig.add_subplot(spec[i,0])
        right=fig.add_subplot(spec[i,1])
        for ax in (left,right):
            ax.tick_params(colors=muted,labelsize=10)
            for sp in ax.spines.values():sp.set_color('#9db0bd')
        left.set_title(f'{titles[i]}\u7684\u65f6\u7a7a\u5206\u5e03  ({units[i]})',loc='left',color=ink)
        cols=['magma','inferno','viridis']
        im=left.pcolormesh(np.r_[t[0],(t[1:]+t[:-1])/2,t[-1]],u['rho_face'],z.T,cmap=cols[i],shading='flat',rasterized=True)
        bar=fig.colorbar(im,ax=left,pad=.025,shrink=.98)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9,colors=muted)
        left.set(xlabel='\u7269\u7406\u65f6\u95f4 (s)',ylabel='\u5f52\u4e00\u5316\u534a\u5f84 \u03c1',xlim=(0,end),ylim=(0,1))
        left.xaxis.set_major_locator(ticker.MaxNLocator(8,integer=True))
        right.set_title(f'{titles[i]}\u7684\u5f84\u5411\u5256\u9762  ({units[i]})',loc='left',color=ink)
        for j,b in enumerate(sel):
            color,dash,marker=styles[j]
            right.plot(rho,z[b],color=color,lw=1.9,ls=dash,marker=marker,markevery=(j,5),mfc='white',ms=5.2,mew=1.2,label=f'{t[b]:g} s')
        right.set(xlabel='\u5f52\u4e00\u5316\u534a\u5f84 \u03c1',xlim=(0,1),ylim=(0,1.20*z[sel].max()))
        right.grid(axis='y',color='#e2eaf0',lw=.8)
        right.legend(loc='upper right',ncol=len(sel),frameon=False,fontsize=9.2,columnspacing=.95,handlelength=2.5,handletextpad=.5)
    fig.text(.08,.034,'\u5de6\u56fe\u7684\u6bcf\u4e00\u5217\u4ee3\u8868\u4e00\u6b21\u5b9e\u9645\u8f93\u51fa\u3002\u53f3\u56fe\u6807\u8bb0\u5728\u5404\u6761\u7ebf\u4e0a\u7684\u70b9\u4e3a\u5f84\u5411\u5355\u5143\u4e2d\u5fc3\uff0c\u53f0\u57fa\u9876\u4f4d\u4e8e\u5f52\u4e00\u5316\u534a\u5f84 0.90\u3002',color=muted,fontsize=10.5)
    fig.savefig(dst/'reference_profiles.png',dpi=165)
    plt.close(fig)
    ids=exact(f,c['t_s'])
    v=f['volume_m3'][ids]
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
    fig.subplots_adjust(left=.111,right=.965,bottom=.125,top=.84,hspace=.4)
    fig.text(.107,.926,f'{prefix}{power:g} MW  |  \u65f6\u95f4\u6b65\u957f\u51cf\u534a\u68c0\u9a8c',fontsize=22,color=ink,weight='bold')
    fig.text(.107,.886,f'\u4e24\u6761\u8f68\u8ff9\u4ece\u540c\u4e00\u521d\u59cb\u72b6\u6001\u72ec\u7acb\u63a8\u8fdb\uff0c\u5728 {len(ids)} \u4e2a\u5171\u540c\u65f6\u95f4\u70b9\u6bd4\u8f83\u5b8c\u6574\u5f84\u5411\u5256\u9762\u3002\u7ea2\u8272\u865a\u7ebf\u4e3a 1% \u9a8c\u6536\u7ebf\u3002',fontsize=11.5,color=muted)
    for i,(ax,k) in enumerate(zip(axes,names)):
        d=f[k][ids]
        score=100*np.sqrt(np.sum(v*(c[k]-d)**2,axis=1)/np.sum(v*d**2,axis=1))
        j=score.argmax()
        ax.set_ylim(0,1.08)
        ax.set_xlim(0,end)
        ax.axhline(1.,color='#b62e38',ls='--',lw=1.4)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.grid(axis='y',ls='-',lw=.65,color='#dbe5ed')
        ax.set_title(f'{titles[i]}      \u6700\u5927\u5dee\u5f02 {score[j]:.4f}%     /     t = {float(c["t_s"][j]):.5g} s',loc='left',fontsize=12,color=ink,pad=7)
        ax.plot(c['t_s'],score,color=['#006774','#2b5695','#754592'][i],lw=1.15)
        ax.scatter(c['t_s'][j],score[j],facecolor='white',edgecolor=ink,s=38,zorder=3)
        ax.set_ylabel('\u76f8\u5bf9\u5dee\u5f02 (%)')
        ax.tick_params(labelsize=9.8,colors=muted)
    axes[-1].set_xlabel('\u7269\u7406\u65f6\u95f4 (s)')
    fig.text(.107,.035,'\u6307\u6807\u4e3a\u4f53\u79ef\u52a0\u6743\u7684\u5747\u65b9\u6839\u5dee\u9664\u4ee5\u7ec6\u6b65\u957f\u5256\u9762\u7684\u5747\u65b9\u6839\u3002\u8be5\u68c0\u9a8c\u53ea\u6bd4\u8f83\u65f6\u95f4\u79bb\u6563\u8bef\u5dee\uff0c\u4e0d\u80fd\u4ee3\u66ff\u7a7a\u95f4\u7f51\u683c\u68c0\u9a8c\u6216\u5b9e\u9a8c\u9a8c\u8bc1\u3002',fontsize=10.5,color=muted)
    fig.savefig(dst/'time_refinement.png',dpi=165)
    plt.close(fig)
if __name__=='__main__':
    r=D/'results'/sys.argv[1]
    power=json.loads((r/'cfg.json').read_text())['sources']['generic_heat']['P_total']/1.e6
    preview='--preview' in sys.argv
    if preview:
        import audit_full as au
        dst=r/'diagnostic_figures'
        dst.mkdir(exist_ok=True)
        a,b=au.data(r)
        c,f=au.arrays(a),au.arrays(b)
        u=choose(f,exact(f,np.arange(0,float(c['t_s'][-1])+1.e-9,2.)))
    else:
        dst=D/'deliverables'/('%gMW'%power)
        c,f,u=[dict(np.load(dst/(fn+'.npz'))) for fn in ('coarse_all_steps','fine_all_steps','reference_2s')]
    render(c,f,u,power,dst,preview)
    print('PLOTS_OK',dst)
