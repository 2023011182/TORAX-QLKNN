"""Finish the full case after both independently advanced branches reach 80 s."""
from export_checked import *
case=sys.argv[1]
root=D/'results'/case
assert case in ['full%d'%i for i in range(17,24)]
assert read(root/'resume.pkl')['t']==80
for job in [
    ['standalone_audit.py',case,'0','0.25','1.5','6','12','20','40','60','80'],
    ['audit_full.py',case,'--export'],
    ['trace_lineage.py',case,'--export'],
    ['present_reference.py',case],
    ['release.py',case]]:
    print('VALIDATION_STAGE',job,flush=True)
    subprocess.run([sys.executable,'-u',str(D/'src'/job[0]),*job[1:]],check=True)
print('FINAL_QA_OK',case,flush=True)
