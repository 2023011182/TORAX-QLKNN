from prepare_integration import src,write_new,replace,batch,code
z=(src/'cross_power.py').read_text()
z=replace(z,"    codes=set()","""    codes=set()
    physics=set()
    drivers={}
    build=json.loads((D/'config/performance/build.json').read_text())
    for name,h in build['sha256'].items():assert sha(Path(name))==h
    library=D.parent/'vendor/QuaLiKiz/lib/libQLK-gcc-release-default-mpi.a'
    reference=(D/'src/qlk_repeat')
    alternative=D/'config/performance/qlk_yield'""")
z=replace(z,'        rck=src[\'hashes\']',"""        rck=src['hashes']
        drivers[p]=set()
        for entry in v['provenance']:
            assert entry['qlk_library']==sha(library)
            assert entry['code']['qlk_repeat']==sha(reference)
            assert entry['driver'] in {'qlk_repeat','qlk_yield'}
            assert entry['all_spectra_from_scratch'] and entry['contour_period']==1
            if entry['driver']=='qlk_yield':
                assert entry['actual_executable']==sha(alternative)
                assert entry['code']['../config/performance/qlk_yield']==sha(alternative)
                assert entry['code']['../config/performance/yield_idle.f90']==sha(D/'config/performance/yield_idle.f90')
            drivers[p].add(entry['driver'])
            physics.add(entry['qlk_library'])
        assert drivers[p]""")
z=replace(z,"    assert len(codes)==1","    assert len(codes)==len(physics)==1")
z=replace(z,"'same_model_binary_and_geometry':True,","""'same_physics_library_and_geometry':True,
            'same_mpi_frontend_binary':len(set.union(*drivers.values()))==1,
            'mpi_frontends_by_MW':{str(p):sorted(v) for p,v in drivers.items()},
            'mpi_frontend_note':'Same original QuaLiKiz library. qlk_yield uses PMPI_Test to yield the dispatcher while idle. Solver, tolerances and physical model are identical. Steps differ adaptively.',
            'qlk_library_sha256':sha(library),
            'mpi_frontends_sha256':{'qlk_repeat':sha(reference),'qlk_yield':sha(alternative)},""")
write_new('cross_power_paced.py',z)
x=batch.replace('advance_retry.py','advance_paced.py').replace('power_sweep_retry.py','power_sweep_paced.py').replace('cross_power.py','cross_power_paced.py')
x=replace(x,'powers=(19,17,21,23)',"""# Distinct, user-provided cloud instances. The two stores are not shared.
site=sys.argv[1] if len(sys.argv)==2 else ''
assert site in ('--compute-sd','--compute-zw')
powers=(23,21) if site=='--compute-sd' else (19,17)
assert set(powers).isdisjoint({19,17} if site=='--compute-sd' else {23,21})""")
x=replace(x,"    assert sys.argv[1:]==['--compute'] and not sys.flags.optimize","""    assert not sys.flags.optimize
    if site=='--compute-sd':
        assert readj(D/'config/performance/equivalence.json')['all_equal']
        assert not (res/'full17').exists() and not (res/'full19').exists()
    else:
        assert all(verified(p) for p in [18,20,22])""")
x=replace(x,"\n    assert all(verified(p) for p in [18,20,22])\n    for name in ('qlk_repeat','QuaLiKiz'):","\n    for name in ('qlk_repeat','qlk_yield','QuaLiKiz'):")
x=replace(x,'[/]advance_(series|guard|retry)','[/]advance_(series|guard|retry|paced)')
x=replace(x,"    subprocess.run([sys.executable,str(src/'cross_power_paced.py'),'--available'],check=True)\n    files=","    if site=='--compute-zw' or any(verified(p) for p in powers):\n        subprocess.run([sys.executable,str(src/'cross_power_paced.py'),'--available'],check=True)\n    files=")
x=replace(x,"    subprocess.run([sys.executable,str(src/'cross_power_paced.py')],check=True)\n    entry(0,'entire_set_verified',manifest=sha(dest/'SHA256SUMS'))","    assert all(verified(n) for n in powers)\n    entry(0,'site_verified',site=site,powers=powers)")
assert code(x,'verified')==code(batch,'verified') and code(x,'refine')==code(batch,'refine')
write_new('power_sweep_paced.py',x)
print('PREPARED_NEW_DRIVERS')
