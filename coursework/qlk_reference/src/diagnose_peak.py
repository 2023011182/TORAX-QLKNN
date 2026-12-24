from export_checked import *
path=D/'results'/sys.argv[1]
def show(f):
    data=read(f)
    c=stack(data['base'])
    u=stack(data['half'])
    q=choose(u,np.arange(1,len(u['t_s']),2))
    x,y=c['T_e_keV'],q['T_e_keV']; w=q['volume_m3']
    err=100*np.sqrt(((x-y)**2*w).sum(axis=1)/((y**2*w).sum(axis=1)))
    ii=np.argmax(err)
    print(f.name,'peak',round(float(err[ii]),4),'at t',round(float(c['t_s'][ii]),4),'err vs cell',np.round(x[ii]-y[ii],3))
    print('Te',np.round(y[ii],2))
    for p in c,q:print('chi_el',np.round(p['chi_e_m2s'][ii][7:24],2))
    for k in ('base','half'):print('stab',k,np.round(np.max([p[3]['stabilization'] for p in data[k]],axis=0),4))
for v in sys.argv[2:]:
    f=path/(v+'.pkl')
    if f.exists():show(f)

