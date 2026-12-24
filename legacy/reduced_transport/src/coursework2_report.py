"""Assemble report content directly from audited experiment results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'coursework2'/'validated'
GROUPS=('A','B','C','single','analytic_discrete')
COLORS=('#5f7890','#d18d38','#16867b','#9568ab','#444444')
SHORT=('A','B','C','S','Analytic')


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def figure_paths(metrics):
    means=metrics['mean_rmse']
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.25),layout='constrained')
    for i,(ax,unit) in enumerate(zip(axes,('Ion T [keV]','Electron T [keV]','Density [1e19 m^-3]'))):
        ax.bar(SHORT,[means[g][i] for g in GROUPS],color=COLORS)
        ax.set_title(unit);ax.set_ylabel('Mean trajectory RMSE');ax.grid(axis='y',alpha=.2)
    fig.savefig(ROOT/'mean_rmse.png',dpi=180);plt.close(fig)
    power=21
    with np.load(ROOT.parent/f'teacher_{power}MW.npz') as f:
        rho=f['rho']; reference=f['profiles'][::8]
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.1),layout='constrained')
    for row,t in enumerate((20,80)):
        for i,(ax,unit) in enumerate(zip(axes[row],('Ion T [keV]','Electron T [keV]','Density [1e19 m^-3]'))):
            ax.plot(rho,reference[t//2,:,i],color='black',ls='--',lw=1.8,label='Reference')
            for group,name,color in zip(GROUPS[:4],SHORT[:4],COLORS):
                with np.load(ROOT/f'{group}_{power}MW.npz') as f:
                    ax.plot(rho,f['profiles'][t//2,:,i],color=color,label=name,lw=1.15)
            ax.set(xlabel='Normalized radius',ylabel=unit,title=f'{t} s');ax.grid(alpha=.18)
    axes[0,0].legend(ncol=2,fontsize=7)
    fig.savefig(ROOT/'profiles_21MW.png',dpi=180);plt.close(fig)


def table(head,rows,caption=None):
    return dict(rows=[head,*rows],caption=caption)


def main():
    metrics=load('metrics');audit=load('audit');gradient=load('gradient_audit')
    assert load('COMPLETE')['done'] and audit['passed']
    texts=json.loads(''.join((ROOT/'report_text.lines').read_text().splitlines()))
    extra=load('report_extra')
    means=metrics['mean_rmse'];names=texts['names']
    point_rows=[[names[g],*[f'{x:.6g}' for x in np.mean([r['point_nrmse'] for r in metrics['cases'] if r['group']==g],axis=0)]] for g in GROUPS[:4]]
    f=lambda x:f'{x:.6g}'
    diffs=lambda baseline:[100*(1-c/b) for b,c in zip(means[baseline],means['C'])]
    summary_rows=[[names[g],*[f(x) for x in means[g]],'3 / 3'] for g in GROUPS]
    details=[[r['power_MW'],names[r['group']],*[f(x) for x in r['rmse']]] for r in metrics['cases']]
    fits=[]
    for g in ('A','B','C','single'):
        h=load(g+'_history');seq=h if isinstance(h,list) else h['validation']
        chosen=min(seq,key=lambda x:x[1])
        fits.append([names[g],f(seq[0][1]),f(chosen[1]),str(chosen[0])])
    max_teacher=max(max(r['medium_fine'].values()) for r in json.loads((ROOT.parent/'teacher_audits.json').read_text()).values())
    figure_paths(metrics)
    pct=lambda x:[f'{v:+.2f}%' for v in x]
    field=['T_i / keV','T_e / keV','n_e / 10\u00b9\u2079 m\u207b\u00b3']
    caption='\u6b63\u503c\u8868\u793a C \u8bef\u5dee\u66f4\u5c0f\uff0c\u8d1f\u503c\u8868\u793a C \u8bef\u5dee\u66f4\u5927\u3002'
    content=dict(title=texts['title'],subtitle=texts['subtitle'],sections=[
      dict(title='\u5b9e\u9a8c\u6982\u8981',paragraphs=texts['summary']+[extra['result']],tables=[table(['\u7ec4\u522b',*field,'\u5b8c\u6210'],summary_rows),
        table(['C \u76f8\u6bd4',*field],[[names[g],*pct(diffs(g))] for g in ('A','B','single')],caption)],
        figures=[dict(path='coursework2/validated/mean_rmse.png',caption='\u4e09\u4e2a\u7559\u51fa\u529f\u7387\u7684\u5e73\u5747\u8f68\u8ff9 RMSE\u3002')]),
      dict(title='\u7269\u7406\u6a21\u578b\u4e0e\u65f6\u95f4\u79bb\u6563',page_break=True,paragraphs=texts['methods']+[extra['numerics'],
        f'\u4e03\u6761\u6559\u5e08\u8f68\u8ff9\u5747\u8dd1\u6ee1 80 \u79d2\u3002\u6700\u540e\u4e24\u6863\u6b65\u957f\u7684\u6700\u5927\u5168\u7a0b\u76f8\u5bf9 RMSE \u4e3a {max_teacher:.3g}\u3002']),
      dict(title='\u56db\u7ec4\u8bad\u7ec3\u4e0e\u9a8c\u8bc1',paragraphs=texts['training']+[extra['setup']],
        tables=[table(['\u7ec4\u522b','\u521d\u59cb\u9a8c\u8bc1\u635f\u5931','\u6700\u4f73\u9a8c\u8bc1\u635f\u5931','\u66f4\u65b0\u6b21\u6570'],fits,
          'A\u3001B \u4f7f\u7528\u9010\u70b9\u635f\u5931\uff0cC\u3001S \u4f7f\u7528\u81ea\u7531\u8f68\u8ff9\u635f\u5931\u3002')]),
      dict(title='\u7559\u51fa\u5de5\u51b5\u7ed3\u679c',page_break=True,paragraphs=texts['evaluation'],tables=[table(['MW','\u7ec4\u522b',*field],details)]),
      dict(title='21 MW \u6e29\u5ea6\u548c\u5bc6\u5ea6\u5256\u9762',page_break=True,
        figures=[dict(path='coursework2/validated/profiles_21MW.png',caption='20 \u79d2\u548c 80 \u79d2\u3002S \u4e3a\u5355\u6b65\u5bf9\u7167\u3002')]),
      dict(title=extra['pointTitle'],page_break=True,paragraphs=[extra['point']], tables=[table(['Group','chi_i','chi_e','D_e'],point_rows)]),
      dict(title='\u9002\u7528\u8303\u56f4\u4e0e\u590d\u73b0',paragraphs=texts['caveats'],notes=[
        f'\u7eaf\u8f68\u8ff9\u68af\u5ea6\u6709\u9650\u5dee\u5206\u76f8\u5bf9\u5dee {gradient["relative_error"]:.3g}\u3002RMSE \u590d\u7b97\u6700\u5927\u7edd\u5bf9\u5dee {audit["rmse_recompute_max_difference"]:.3g}\u3002',
        '\u4e91\u7aef\u6570\u636e\u548c\u6743\u91cd\u5728 coursework2/validated/\uff0c\u53c2\u8003\u8f68\u8ff9\u5728 coursework2/\uff0c\u6e90\u7801\u5728 src/standalone_transport.py \u548c src/coursework2_*.py\u3002'] )])
    (ROOT/'report_content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
