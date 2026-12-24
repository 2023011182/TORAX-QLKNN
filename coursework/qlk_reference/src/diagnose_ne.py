from export_checked import *
path=D/'results'/sys.argv[1]
def show(f):
    if not f.exists():return
    d=read(f)
    c=stack(d['base'])
    q=choose(stack(d['half']),np.arange(1,len(d['half']),2))
    k='n_e_m3'
    x,y=c[k],q[k]
    v=q['volume_m3']
    rr=100*np.sqrt(((x-y)**2*v).sum(axis=1)/((y**2*v).sum(axis=1)))
    j=rr.argmax()
    print(f.stem,'max',(round(float(c['t_s'][j]),3),round(float(rr[j]),4)), 'end',round(float(rr[-1]),4),'ne% deviations at rho=.02,.18,.34,.50,.66,.82',np.round((100*(x[-1]/y[-1]-1))[0:22:4],3))
for x in [44,46,47,48,49,50,51,51.5,52,53]:show(path/('interval_%g.pkl'%x))
for f in sorted(path.glob('diagnostic_53_*.pkl')):show(f)

