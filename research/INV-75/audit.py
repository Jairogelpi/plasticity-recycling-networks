import os, re, json, subprocess as sp, tempfile
from pathlib import Path
src = Path(__file__).resolve().parent
os.chdir(src)
os.environ['LEAN_PATH'] = str(src)
names = ['Future.'+n for n in re.findall(r'^theorem (\w+)',Path('Future.lean').read_text(),re.M)]
assert len(names) == 16
sp.run(['lean','-o','Future.olean','Future.lean'],check=True)
sp.run(['leanchecker','-v','Future'],check=True)
with tempfile.TemporaryDirectory() as tmp:
    audit = Path(tmp)/'Check.lean'
    audit.write_text('import Future\n'+''.join('#print axioms '+n+'\n' for n in names))
    log=sp.check_output(['lean',str(audit)],text=True)
    assert 'sorryAx' not in log and 'trustCompiler' not in log
    print(log,flush=True)
    cfg=Path(tmp)/'policy.json'
    cfg.write_text(json.dumps(dict(use_stdin=True,num_threads=2,pp_to_stdout=True,pp_declars=[],print_success_message=True,
        stack_size_bytes=134217728, permitted_axioms=['propext','Classical.choice','Quot.sound'],
        unpermitted_axiom_hard_error=True,nat_extension=True,string_extension=True)))
    with sp.Popen(['leanexport','Future','--',*names],stdout=sp.PIPE) as export:
        sp.run(['nanoda_bin',str(cfg)],stdin=export.stdout,check=True)
        assert export.wait()==0
