"""Independent all-step and output-time checks. Never alters trajectories."""
from export_checked import *
import csv
from pathlib import Path
base=D/'deliverables'
order=[18,20,22,19,17,21,23]
def check(p):
    path=base/('%dMW'%p)
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True,cwd=path)
    v=json.loads((path/'validation.json').read_text())
    assert v['complete'] and v['passed_to_end'] and v['power_MW']==p
    c,f,u=[dict(np.load(path/(n+'.npz'),allow_pickle=False)) for n in (
             'coarse_all_steps','fine_all_steps','reference_2s')]
    assert np.allclose(c['t_s'],f['t_s'][::2],rtol=0.,atol=1.e-10)
    idx=np.array([np.argmin(abs(c['t_s']-t)) for t in u['t_s']])
    assert np.max(abs(c['t_s'][idx]-u['t_s']))<1.e-10
    assert np.array_equal(c['rho'],u['rho']) and np.array_equal(f['rho'],u['rho'])
    pts=[]
    for key in (*names,'q_face','W_thermal_J'):
        a,b=c[key],f[key][::2]
        assert np.min(b)>0 and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        assert np.array_equal(b[idx],u[key])
        err=np.abs(a-b)/np.abs(b)*100.
        i=np.unravel_index(int(np.argmax(err)),err.shape)
        j=np.unravel_index(int(np.argmax(err[idx])),err[idx].shape)
        grid='rho_face' if key=='q_face' else 'rho'
        if key in names:
            # Compute the registered norm independently, time by time.
            vol=c['volume_m3']
            assert np.allclose(vol,f['volume_m3'][::2],rtol=1.e-10,atol=1.e-12)
            d=np.linalg.norm((a-b)*np.sqrt(vol),axis=1)/np.linalg.norm(b*np.sqrt(vol),axis=1)
            assert np.max(d)<.01 and np.isclose(np.max(d),v['grid_comparison'][key]['max_ratio'],rtol=1.e-10,atol=1.e-12)
            norm=float(np.max(d)*100)
        else:norm=''
        pts.append(dict(MW=p,field=key,profile_max_pct=norm,point_max_pct=float(err[i]),
                 time_s=float(c['t_s'][i[0]]),rho=float(c[grid][i[1]]) if len(i)>1 else '',
                 coarse_value=float(a[i]),fine_value=float(b[i]),abs_difference=float(abs(a[i]-b[i])),
                 sample_2s_point_max_pct=float(err[idx][j]),sample_2s_time_s=float(u['t_s'][j[0]]),
                 sample_2s_rho=float(u[grid][j[1]]) if len(j)>1 else ''))
    # Compare actual measured-in-simulation samples. No interpolation of maxima.
    x=f['T_e_keV'][:,0]
    y=u['T_e_keV'][:,0]
    i=int(np.argmax(x))
    j=int(np.argmax(y))
    assert x[i]>=y[j]
    peak=dict(MW=p,rho=float(f['rho'][0]),fine_t_s=float(f['t_s'][i]),fine_Te_keV=float(x[i]),
              sample_t_s=float(u['t_s'][j]),sample_Te_keV=float(y[j]),missed_keV=float(x[i]-y[j]),
              missed_pct=float(100*(x[i]-y[j])/x[i]),sample_minus_fine_time_s=float(u['t_s'][j]-f['t_s'][i]))
    print(p,'MW max point %',*[round(z['point_max_pct'],4) for z in pts],
          'max at 2s',*[round(z['sample_2s_point_max_pct'],4) for z in pts[:3]],
          'Te peak',round(peak['fine_t_s'],3),'s loss %',round(peak['missed_pct'],4),flush=True)
    return pts,peak

def table(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as fout:
        writer=csv.DictWriter(fout,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with open(path,encoding='utf-8') as fin:
        out=list(csv.DictReader(fin))
        assert len(rows)==len(out)
        assert all(all(str(a[k])==b[k] for k in a) for a,b in zip(rows,out))

def main():
    pts=[]
    peaks=[]
    preview=sys.argv[1:]==['--available']
    assert preview or sys.argv[1:]==['--export']
    for p in order:
        logfile=D/'logs'/f'qa{p}.log'
        if preview and not (logfile.is_file() and 'FINAL_QA_OK' in logfile.read_text()):continue
        rows,peak=check(p)
        pts.extend(rows)
        peaks.append(peak)
    if preview:return
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=base,check=True)
    assert len(pts)==35 and len(peaks)==7
    output=base/'diagnostics'
    output.mkdir(exist_ok=True)
    table(output/'pointwise_check.csv',pts)
    table(output/'sampling_check.csv',peaks)
    labels=['\u79bb\u5b50\u6e29\u5ea6','\u7535\u5b50\u6e29\u5ea6','\u7535\u5b50\u5bc6\u5ea6']
    def maxima(records,field):
        return max(records,key=lambda x:x[field])
    summaries=[]
    for name,desc in zip(names,labels):
        records=[r for r in pts if r['field']==name]
        u=maxima(records,'point_max_pct')
        v=maxima(records,'sample_2s_point_max_pct')
        m=max(q['profile_max_pct'] for q in records)
        summaries.append(f"{desc}    {m:.4f}%    {u['point_max_pct']:.4f}%    {u['MW']} MW    {u['time_s']:.4f} \u79d2    {u['rho']:.2f}    {v['sample_2s_point_max_pct']:.4f}%")
    text='\n'.join(summaries)
    h=maxima(peaks,'missed_pct')
    peaktab='\n'.join(f"{v['MW']:2}      {v['fine_t_s']:7.4f}    {v['fine_Te_keV']:8.4f}    {v['sample_t_s']:5.1f}    {v['sample_Te_keV']:8.4f}    {v['missed_pct']:6.3f}%" for v in peaks)
    guide=f"""\u8865\u5145\u6570\u503c\u68c0\u67e5  |  17 \u81f3 23 MW \u7535\u6d41\u722c\u5347\u5de5\u51b5

\u4e00\u3001\u5256\u9762\u5dee\u5f02\u548c\u5c40\u90e8\u5dee\u5f02
\u5728\u7c97\u3001\u7ec6\u4e24\u6761\u8f68\u8ff9\u5171\u540c\u7684\u65f6\u95f4\u70b9\uff0c\u6309\u5355\u5143\u4f53\u79ef\u52a0\u6743\u8ba1\u7b97\u5256\u9762\u76f8\u5bf9\u5747\u65b9\u6839\u5dee\u5f02\uff0c\u53d6\u5404\u5de5\u51b5\u5168\u65f6\u6bb5\u6700\u5927\u503c\u3002\u72ec\u7acb\u590d\u6838\u4e86\u8be5\u6307\u6807\u4e0e validation.json \u7684\u4e00\u81f4\u6027\u30021% \u7684\u9a8c\u6536\u7ebf\u53ea\u9002\u7528\u4e8e\u8fd9\u4e2a\u6307\u6807\u3002
\u5c40\u90e8\u5dee\u5f02\u5728\u6bcf\u4e2a\u7f51\u683c\u70b9\u5206\u522b\u8ba1\u7b97\uff0c\u6570\u503c\u4e3a\u7c97\u3001\u7ec6\u89e3\u4e4b\u5dee\u7684\u7edd\u5bf9\u503c\u9664\u4ee5\u7ec6\u89e3\u7684\u7edd\u5bf9\u503c\u3002\u4e0b\u8868\u4e2d\u529f\u7387\u3001\u65f6\u523b\u3001\u534a\u5f84\u7ed9\u51fa\u5168\u65f6\u95f4\u7f51\u683c\u5c40\u90e8\u6700\u5927\u503c\u51fa\u73b0\u7684\u4f4d\u7f6e\u3002\u672b\u5217\u4ec5\u5728 0\u30012\u30014\u3001\u2026\u300180 \u79d2\u8fd9 41 \u4e2a\u76f4\u63a5\u8f93\u51fa\u65f6\u523b\u4e0a\u641c\u7d22\u5c40\u90e8\u6700\u5927\u503c\uff0c\u4f4d\u7f6e\u8be6\u89c1 pointwise_check.csv\u3002

\u53d8\u91cf       \u5256\u9762\u6700\u5927\u503c  \u5c40\u90e8\u6700\u5927\u503c  \u529f\u7387    \u65f6\u523b    \u534a\u5f84    \u8f93\u51fa\u65f6\u523b\u5c40\u90e8\u6700\u5927\u503c
{text}

pointwise_check.csv \u8fd8\u8bb0\u5f55\u5404\u5de5\u51b5\u5b89\u5168\u56e0\u5b50 q \u548c\u603b\u70ed\u50a8\u80fd\u7684\u5dee\u5f02\u3002\u5b89\u5168\u56e0\u5b50\u4f4d\u4e8e\u7f51\u683c\u9762\uff0c\u6e29\u5ea6\u548c\u5bc6\u5ea6\u4f4d\u4e8e\u5355\u5143\u4e2d\u5fc3\u3002\u70ed\u50a8\u80fd\u662f\u5168\u7b49\u79bb\u5b50\u4f53\u603b\u91cf\uff0c\u534a\u5f84\u7559\u7a7a\u3002\u4e24\u79cd\u5185\u90e8\u65f6\u95f4\u6b65\u957f\u5bf9\u5e94\u7684\u89e3\u90fd\u5b58\u5728\u79bb\u6563\u8bef\u5dee\uff0c\u4e8c\u8005\u4e4b\u5dee\u63cf\u8ff0\u6b65\u957f\u654f\u611f\u6027\u3002

\u4e8c\u3001\u56fa\u5b9a\u8f93\u51fa\u95f4\u9694\u5bf9\u65e9\u671f\u7535\u5b50\u6e29\u5ea6\u5cf0\u503c\u7684\u5f71\u54cd
\u6bcf\u6761\u8f68\u8ff9\u90fd\u5728\u6700\u5185\u4fa7\u5f84\u5411\u5355\u5143\uff08\u5f52\u4e00\u5316\u534a\u5f84 {peaks[0]['rho']:.2f}\uff09\u6bd4\u8f83\u7ec6\u89e3\u5168\u90e8\u5df2\u8ba1\u7b97\u65f6\u523b\u4e0e 2 \u79d2\u8f93\u51fa\u5b50\u96c6\u3002\u5cf0\u503c\u964d\u5e45\u4e3a\u4e24\u7ec4\u6700\u5927\u7535\u5b50\u6e29\u5ea6\u4e4b\u5dee\u9664\u4ee5\u7ec6\u89e3\u5168\u90e8\u65f6\u523b\u4e2d\u7684\u6700\u5927\u503c\u3002\u6240\u6709\u6570\u503c\u5747\u53d6\u81ea\u76f4\u63a5\u4fdd\u5b58\u7684\u72b6\u6001\u3002\u8fd9\u91cc\u6bd4\u8f83\u7684\u662f\u79bb\u6563\u65f6\u523b\u7684\u6700\u5927\u503c\u3002

\u529f\u7387   \u7ec6\u89e3\u65f6\u523b    \u7ec6\u89e3\u5cf0\u503c    \u53d6\u6837\u65f6\u523b    \u53d6\u6837\u5cf0\u503c    \u5cf0\u503c\u964d\u5e45
{peaktab}

\u5355\u4f4d\u4e3a MW\u3001\u79d2\u548c keV\u3002\u5cf0\u503c\u76f8\u5bf9\u964d\u5e45\u6700\u5927\u7684\u662f {h['MW']} MW\uff0c\u964d\u5e45\u4e3a {h['missed_pct']:.3f}%\u3002\u5bf9\u5cf0\u503c\u6216\u542f\u52a8\u77ac\u6001\u505a\u8bc4\u4ef7\u65f6\uff0c\u5efa\u8bae\u8bfb\u53d6\u5bf9\u5e94\u5de5\u51b5\u7684 fine_all_steps.npz \u4e0e t_s\u3002\u5bf9\u56fa\u5b9a 2 \u79d2\u76ee\u6807\u8bad\u7ec3\u65f6\uff0c\u53ef\u4f7f\u7528 reference_2s.npz\u3002\u4e24\u5957\u6570\u636e\u6765\u81ea\u540c\u4e00\u6761\u7ec6\u6b65\u957f\u89e3\uff0c\u4e0d\u80fd\u5f53\u4f5c\u4e24\u7ec4\u72ec\u7acb\u6837\u672c\u3002\u539f\u5b9a\u7684\u8bad\u7ec3\u3001\u9a8c\u8bc1\u548c\u6d4b\u8bd5\u5212\u5206\u4fdd\u6301\u4e0d\u53d8\u3002
"""
    (output/'README_zh.txt').write_text(guide,encoding='utf-8')
    with (output/'SHA256SUMS').open('w') as fh:
        for name in ('pointwise_check.csv','sampling_check.csv','README_zh.txt','../SHA256SUMS','../../src/pointwise_check.py'):
            fh.write(sha(output/name)+'  '+name+'\n')
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=output,check=True)
    print('DIAGNOSTICS_VALIDATED')
if __name__=='__main__':main()
